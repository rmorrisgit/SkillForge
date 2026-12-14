// SkillForge Lab, Skill Library > Libraries: capability libraries as catalogue entries with their details in the shared detail panel (skills.js),
// plus the library workflows that used to live on the Capabilities page:
//   Libraries category     one card per library (name, type, capabilities, capability sets, status); details: Overview, Capabilities, Capability sets, Management
//   Create capability set  a dedicated view: one library, its versions, then name, authorizations and the review (capabilities/manifest)
//   Combine libraries      a dedicated view: versions of compatible libraries adopted into one library (capabilities/combine)
//   Create empty library, Import library package, Human-reference capabilities: small dedicated views opened from the catalogue's Library actions menu
//   Refine capability      a section of a registered skill's Overview (capabilities/refine)
// Every operation calls the endpoint it always did; nothing here decides what is registered, accepted, frozen or evaluated.
// Text from libraries, manifests and imported packages is untrusted: it is only ever inserted with el() / textContent.
"use strict";

const Libs = (() => {
    const { PRIMITIVE_ACTIONS, isLlm, isProd, short, plural, keyOf, setUrl, trainUrl, entryUrl, evalUrl, libName, libTitle, badge, kindBadge, originBadge, eligBadge, verStatusBadge,
            setKindBadge, versionsOf, eligibility, msg, checkItems } = CAP;
    const SK = () => window.SKM;
    const tabsBar = () => document.getElementById("sk-m-tabs");

    let OV = null, OPT = null, DLIBS = [], loaded = false, loadError = null, host = null, openKey = null, lSec = "overview", mgmt = "export";
    const q = { search: "", kind: "", status: "" };
    let readyResolve;
    const ready = new Promise((r) => { readyResolve = r; });
    const byKey = (k) => (OV ? OV.libraries.find((l) => l.library === k) : undefined);
    const libLabel = (k) => { const l = byKey(k); return l ? libName(l) : k; };
    const nCaps = (l) => l.skills.length;
    const nVers = (l) => l.skills.reduce((n, s) => n + s.versions.length, 0);

    async function load() {
        try {
            [OV, OPT] = await Promise.all([api("capabilities/overview"), api("capabilities/options")]);
            loadError = null;
            try { DLIBS = (await api("discovery/libraries")).libraries; } catch { DLIBS = []; }
        } catch (e) { OV = OV || null; loadError = e.message; }
        loaded = true;
        readyResolve();
        render();
        if (openKey && OV && !byKey(openKey)) SK().close();
    }

    async function refreshAll() {                          // after a change: libraries, capability sets, counts and lists
        await Promise.all([load(), CapSets.load()]);
        SK().afterSets();
    }

    // ---- the catalogue category -------------------------------------------------------------------------------------------------------------------

    function statusOf(l) {
        const e = eligibility(l);
        if (!e.total) return { group: "other", badges: [badge("", "empty", "no capability version is registered in this library yet")] };
        const b = [];
        if (e.production && !e.nonProduction) b.push(badge("done", "production", "every usable version is LLM-discovered"));
        else if (e.nonProduction && !e.production) b.push(badge("stopped", "non-production", "no LLM-discovered version: a set from it is non-production"));
        else if (e.production) b.push(badge("running", "mixed eligibility", `${e.production} production and ${e.nonProduction} non-production version(s)`));
        if (e.notUsable) b.push(badge("failed", `${e.notUsable} not validated`, "imported versions that cannot be used until they are validated on this machine"));
        const group = e.notUsable ? "failed" : e.nonProduction ? "reference" : "registered";
        return { group, badges: b };
    }

    function filtered() {
        const words = q.search.trim().toLowerCase().split(/\s+/).filter(Boolean);
        return OV.libraries.filter((l) => {
            if (q.kind && l.kind !== q.kind) return false;
            const e = eligibility(l);
            if (q.status === "imported" && !l.imported) return false;
            if (q.status === "unvalidated" && !e.notUsable) return false;
            if (q.status === "nonproduction" && !e.nonProduction) return false;
            if (q.status === "empty" && e.total) return false;
            if (q.status === "no-sets" && l.manifests.length) return false;
            if (words.length) {
                const hay = [libName(l), l.library, l.library_id, l.kind, ...l.skills.map((s) => s.name), ...l.skills.map((s) => s.skill_id)].join(" ").toLowerCase();
                if (!words.every((w) => hay.includes(w))) return false;
            }
            return true;
        }).sort((a, b) => libName(a).localeCompare(libName(b)));
    }

    function libCard(l) {
        const st = statusOf(l), on = l.library === openKey;
        const node = el("div", { class: `lib-item sk-row cs-card g-${st.group}${on ? " sel" : ""}`, tabindex: 0, role: "button", "data-lib": l.library, "aria-current": on ? "true" : "false",
            "aria-label": `${libName(l)}: show details`, title: libTitle(l) },
            el("div", { class: "sk-rmain" },
                el("div", { class: "sk-name" }, el("b", { title: libName(l) }, libName(l)), kindBadge(l.kind)),
                el("div", { class: "sk-rmeta" }, `${plural(nCaps(l), "capability", "capabilities")} · ${plural(l.manifests.length, "capability set")}`),
                el("div", { class: "sk-badges" }, ...st.badges, l.imported ? badge("", "imported", `imported from ${l.imported.source_library_id} (${l.imported.status})`) : null)));
        node.addEventListener("click", () => open(l.library));
        node.addEventListener("keydown", (ev) => { if (ev.target === node && (ev.key === "Enter" || ev.key === " ")) { ev.preventDefault(); open(l.library); } });
        return node;
    }

    function sel(label, key, options) {
        const s = el("select", { "aria-label": label }, ...options.map(([v, t]) => el("option", { value: v, selected: q[key] === v }, t)));
        s.addEventListener("input", () => { q[key] = s.value; renderGrid(); });
        return el("label", {}, el("span", {}, label), s);
    }

    function render() {
        if (!host) return;
        if (!loaded) { host.replaceChildren(el("div", { class: "empty" }, "Loading capability libraries…")); return; }
        if (!OV) { host.replaceChildren(el("div", { class: "msg bad" }, `Could not load the capability libraries: ${loadError}`)); return; }
        const search = el("input", { type: "text", id: "lib-search", placeholder: "library, capability, identity…", spellcheck: "false", autocomplete: "off", value: q.search });
        search.addEventListener("input", () => { q.search = search.value; renderGrid(); });
        const bar = el("div", { class: "sk-toolbar cs-toolbar", role: "search" },
            el("label", { class: "sk-search" }, el("span", {}, "Search"), search),
            sel("Capability type", "kind", [["", "any capability type"], ["reactive", "reactive"], ["predictive", "predictive"]]),
            sel("Status", "status", [["", "any status"], ["nonproduction", "has non-production versions"], ["unvalidated", "has versions not validated"], ["imported", "imported"], ["no-sets", "no capability sets"], ["empty", "empty"]]));
        const row = el("div", { class: "sk-toolbar-row" },
            el("span", { class: "hint", id: "lib-count" }), helpTip("About capability libraries", OV.note || "", " A library holds registered capability versions and the capability sets frozen from them."),
            el("span", { class: "sk-spacer" }),
            el("button", { class: "small", type: "button", id: "lib-clear", onclick: () => { Object.assign(q, { search: "", kind: "", status: "" }); render(); } }, "Clear filters"));
        host.replaceChildren(bar, row, ...OV.problems.map((p) => el("div", { class: "msg bad" }, p)), el("div", { class: "sk-results", id: "lib-grid" }));
        renderGrid();
    }

    function renderGrid() {
        const grid = document.getElementById("lib-grid");
        if (!grid || !OV) return;
        const rows = filtered(), y = grid.scrollTop;
        document.getElementById("lib-count").textContent = `${rows.length} of ${OV.libraries.length}`;
        if (!OV.libraries.length) grid.replaceChildren(el("div", { class: "empty-state sk-full", id: "libs-empty" }, el("b", {}, "No capability library yet"),
            el("div", { class: "hint" }, "Discovery registers accepted capabilities into a library. You can also create an empty library or import a library package."),
            el("div", { class: "actions" }, el("button", { class: "small", type: "button", onclick: () => openView("fresh") }, "Create empty library"),
                el("button", { class: "small", type: "button", onclick: () => openView("import") }, "Import library package…"), el("a", { class: "btn small", href: "/discovery.html" }, "Discover skills"))));
        else if (!rows.length) grid.replaceChildren(el("div", { class: "empty sk-full" }, "No libraries match these filters."));
        else grid.replaceChildren(...rows.map(libCard));
        grid.scrollTop = y;
    }

    function mount(h) { host = h; render(); }
    function closed() {                                    // another entry is shown in the detail panel (or none)
        openKey = null;
        document.getElementById("sk-ms")?.classList.remove("view-full");
        for (const c of document.querySelectorAll("#lib-grid .lib-item")) { c.classList.remove("sel"); c.setAttribute("aria-current", "false"); }
    }

    // ---- one library (the detail panel) ----------------------------------------------------------------------------------------------------------

    const LIB_TABS = [["overview", "Overview"], ["capabilities", "Capabilities"], ["sets", "Capability sets"], ["management", "Management"]];

    function open(key, section, quiet) {
        const l = byKey(key);
        if (!l) { toast(`Library ${key} was not found`); return; }
        openKey = key;
        if (section) lSec = section;
        SK().token();
        SK().show(key, quiet, "library");
        head(l);
        drawTabs(l);
        body(l);
        for (const c of document.querySelectorAll("#lib-grid .lib-item")) { const on = c.dataset.lib === key; c.classList.toggle("sel", on); c.setAttribute("aria-current", String(on)); }
        SK().loaded();
    }

    function head(l) {
        const e = eligibility(l);
        SK().head(libName(l), `${plural(nCaps(l), "capability", "capabilities")} · ${plural(l.manifests.length, "capability set")}`, kindBadge(l.kind), l.imported ? badge("", "imported") : null,
            e.total ? null : badge("", "empty"));
        SK().foot(el("button", { class: "small primary", type: "button", id: "lib-create-set", title: "Create a capability set from this library's versions", onclick: () => openView("create", { library: l.library }) }, "Create capability set"),
            el("button", { class: "small", type: "button", id: "lib-combine", title: "Combine this library's versions with other libraries' into one library", onclick: () => openView("combine", { library: l.library }) }, "Combine libraries…"));
    }

    function drawTabs(l) {
        const bar = tabsBar();
        bar.hidden = false;
        bar.replaceChildren(...LIB_TABS.map(([k, label]) => el("button", { class: `small chip-btn${lSec === k ? " on" : ""}`, type: "button", role: "tab", "aria-selected": String(lSec === k), "data-tab": k,
            onclick: () => { lSec = k; drawTabs(l); body(l); } }, label)));
    }

    function body(l) {
        const b = SK().body();
        b.replaceChildren(({ overview: overviewTab, capabilities: capabilitiesTab, sets: setsTab, management: managementTab })[lSec](l));
    }

    function overviewTab(l) {
        const e = eligibility(l), nodes = [];
        if (l.imported) nodes.push(el("div", { class: "msg warn" }, `Imported from ${l.imported.source_library_id || "another library"} (${l.imported.status}); imported versions cannot be used until they are validated on this machine (Management › Validate imported versions).`));
        nodes.push(sectionBox("Summary", kvTable([["Name", libName(l)], ["Capability type", kindBadge(l.kind)], ["Registered capabilities", String(nCaps(l))], ["Capability versions", String(nVers(l))], ["Capability sets", String(l.manifests.length)]])));
        nodes.push(sectionBox("Production eligibility", e.total ? el("div", {}, kvTable([
            ["Production", `${e.production} version${e.production === 1 ? "" : "s"}`, "LLM-discovered and usable: can be part of a production set"],
            ["Non-production", `${e.nonProduction} version${e.nonProduction === 1 ? "" : "s"}`, "hand-written, reference or fixture versions: a set containing one is non-production"],
            ["Not validated", `${e.notUsable} version${e.notUsable === 1 ? "" : "s"}`, "imported versions that cannot be put in a set yet"]]),
            el("div", { class: "hint" }, "Indicative only: a capability set is checked again, by the server, when it is created.")) : el("div", { class: "hint" }, "No capability version is registered in this library yet.")));
        const imp = l.imported;
        nodes.push(el("details", { class: "advanced", id: "lib-tech" }, el("summary", {}, "Technical details"), kvTable([
            ["Library identity", l.library_id ? el("span", { class: "mono" }, l.library_id) : "no identity yet (given the first time it registers, snapshots or exports)"],
            ["Location", el("span", { class: "mono" }, `runs/${l.library}`)],
            ["Imported at", imp ? imp.imported_at : null], ["Source library identity", imp ? imp.source_library_id : null], ["Import status", imp ? imp.status : null], ["Exported from", imp ? imp.exported_from : null]].filter(([k, v]) => v !== null || !/^(Imported|Source|Import|Exported)/.test(k)))));
        return el("div", {}, nodes);
    }

    function capabilitiesTab(l) {
        const items = versionsOf(l);
        if (!items.length) return el("div", { class: "empty" }, "No capability version is registered in this library yet. Discovery registers accepted capabilities into a library.");
        const cols = [["w-name", "capability"], ["w-ver", "version"], ["w-origin", "origin"], ["w-elig", "eligibility"], ["w-status", "status"], ["w-act", ""]];
        const table = el("div", { class: "table-wrap" }, el("table", { class: "data cap-tbl lib-caps" },
            el("colgroup", {}, ...cols.map(([c]) => el("col", { class: c }))), el("thead", {}, el("tr", {}, ...cols.map(([, h]) => el("th", {}, h)))),
            el("tbody", {}, ...items.map(({ skill, v }) => {
                const name = v.name || skill.name || skill.skill_id, ref = `${skill.skill_id}@v${v.version}`, id = `lib:${l.library}:${skill.skill_id}:v${v.version}`;
                return el("tr", { "data-ref": ref },
                    el("td", {}, el("a", { class: "cap-name", href: entryUrl(l.library, skill.skill_id, v.version), title: `Open ${name} (${ref}): source, evaluation evidence and history`,
                        onclick: (ev) => { ev.preventDefault(); SK().openSkill(id); } }, name)),
                    el("td", { class: "mono", title: `sha256 ${v.sha256 || "not recorded"}` }, ref), el("td", {}, originBadge(v.origin)), el("td", {}, eligBadge(v, l.kind)), el("td", {}, verStatusBadge(v)),
                    el("td", {}, el("div", { class: "actions" }, v.usable ? el("a", { href: evalUrl(l.library, skill.skill_id, v.version), title: "Open Evaluation with this capability selected" }, "Evaluate") : null,
                        skill.versions.length > 1 ? el("a", { href: `/skills.html?q=${encodeURIComponent(skill.skill_id)}`, title: "every version of this capability in the Skill Library: tick two or more, then Compare" }, "Compare versions") : null)));
            }))));
        // acceptance, derivation and lineage of every version: collapsed, the full record is in each capability's inspector
        const lineage = el("details", { class: "advanced", id: "lib-lineage" }, el("summary", {}, "Acceptance, derivation and lineage"),
            el("div", { class: "table-wrap" }, el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, ...["version", "acceptance · evidence", "derivation", "parent"].map((h) => el("th", {}, h)))),
                el("tbody", {}, ...items.map(({ skill, v }) => { const acc = v.acceptance || {};
                    return el("tr", {}, el("td", { class: "mono" }, `${skill.skill_id}@v${v.version}`), el("td", {}, `${acc.mode || "—"}${acc.evidence_level ? " · " + acc.evidence_level : ""}`),
                        el("td", {}, v.derivation || "—"), el("td", { class: "mono" }, v.parent ? `${v.parent.skill_id}@v${v.parent.version}` : "—")); })))));
        return el("div", {}, table, lineage);
    }

    function setsTab(l) {
        if (!l.manifests.length) return el("div", { class: "empty-state" }, el("b", {}, "No capability sets from this library yet"),
            el("div", { class: "hint" }, "A capability set freezes exact versions of this library's capabilities, in action order, for Hybrid PPO."),
            el("div", { class: "actions" }, el("button", { class: "small primary", type: "button", onclick: () => openView("create", { library: l.library }) }, "Create capability set")));
        return el("div", { class: "lib-sets" }, ...l.manifests.map((m) => {
            const cs = CapSets.byId(m.id) || CapSets.byId(m.manifest_hash);
            return el("div", { class: "lib-set", "data-set": m.id },
                el("div", { class: "lib-set-head" }, el("a", { href: setUrl(m.id), onclick: (ev) => { ev.preventDefault(); SK().openSet(m.id); }, title: "Open this capability set in the inspector" }, el("b", {}, cs ? cs.name : `Capability set ${short(m.manifest_hash)}`)),
                    setKindBadge(m.production)),
                el("div", { class: "mono hint" }, m.capabilities.map((c) => `${c.skill_id}@v${c.version}`).join(", ") || "no capabilities"),
                el("div", { class: "actions" }, el("button", { class: "small", type: "button", onclick: () => SK().openSet(m.id) }, "Open set"),
                    el("a", { class: "btn small cs-configure-link", href: trainUrl(m), title: "Opens Training with this set selected; nothing is queued" }, "Configure training")));
        }));
    }

    // Management: one action at a time (export, validate, recover, manifest snapshot); advanced details stay collapsed
    const MGMT = [["export", "Export"], ["validate", "Validate imported versions"], ["recover", "Check interrupted registrations"], ["manifest", "Create manifest snapshot"]];
    function managementTab(l) {
        const panel = el("div", { class: "lib-mgmt-panel", id: "mgmt-panel" });
        const bar = el("div", { class: "chips lib-mgmt-bar", role: "tablist", "aria-label": "library operations" });
        const draw = () => {
            bar.replaceChildren(...MGMT.map(([k, label]) => el("button", { class: `small chip-btn${mgmt === k ? " on" : ""}`, type: "button", role: "tab", "aria-selected": String(mgmt === k), "data-mgmt": k,
                onclick: () => { mgmt = k; draw(); } }, label)));
            panel.replaceChildren(({ export: exportPanel, validate: validatePanel, recover: recoverPanel, manifest: manifestPanel })[mgmt](l));
        };
        draw();
        return el("div", {}, bar, panel);
    }

    function exportPanel(l) {
        const u = `/api/capabilities/export?library=${encodeURIComponent(l.library)}`;
        return el("div", { class: "cap-form" }, el("div", { class: "actions" }, el("a", { class: "btn small", id: "lib-export", href: u }, "Export library package"),
            el("a", { class: "btn small", id: "lib-export-full", href: `${u}&discovery=1` }, "Export library with discovery records")),
            el("div", { class: "hint" }, "A package holds the library's registered versions and identity, ready to import on another machine. Including the discovery records adds the runs that produced them."));
    }

    function configSelect() { return el("select", { id: "mg-config" }, ...(OPT ? OPT.configs : []).map((c) => el("option", { value: c }, c))); }

    function validatePanel(l) {
        const cfg = configSelect(), out = el("div", { id: "mg-validate-msg" });
        const pending = versionsOf(l).filter(({ v }) => !v.usable).length;
        const btn = el("button", { class: "small primary", type: "button", id: "mg-validate" }, "Validate imported versions");
        btn.addEventListener("click", async () => {
            try { const j = await api("capabilities/validate", { library: l.library, config: cfg.value }); out.replaceChildren(el("div", { class: "msg ok" }, `Queued job ${j.id}. Runs shows its progress.`)); toast(`queued job ${j.id} (Runs page shows progress)`); }
            catch (e) { out.replaceChildren(el("div", { class: "msg bad" }, e.message)); }
        });
        return el("div", { class: "cap-form" }, el("div", { class: "hint" }, pending ? `${plural(pending, "version")} of this library ${pending === 1 ? "is" : "are"} not validated on this machine.` : "Every version in this library is usable here."),
            el("label", {}, "Protocol configuration (validation re-runs this evaluation)", cfg), el("div", { class: "cap-actions" }, btn), out);
    }

    function recoverPanel(l) {
        const out = el("div", { id: "mg-recover-msg" });
        const btn = el("button", { class: "small primary", type: "button", id: "mg-recover" }, "Check interrupted registrations");
        btn.addEventListener("click", async () => {
            try {
                const r = await api("capabilities/recover", { library: l.library });
                out.replaceChildren(el("div", { class: `msg ${r.clean ? "ok" : "bad"}` }, r.clean ? "clean: no interrupted registration found" :
                    `leftovers: ${[...r.orphan_versions, ...r.temporary, ...r.unindexed_skills].join(", ") || "—"}${r.missing_versions.length ? "; missing: " + r.missing_versions.join(", ") : ""}`));
                if (!r.clean) {
                    const apply = el("button", { class: "small", type: "button", id: "mg-recover-apply" }, "Remove leftovers (registered versions are never touched)");
                    armedClick(apply, async () => { try { await api("capabilities/recover", { library: l.library, apply: true }); btn.click(); } catch (e) { toast(e.message); } });
                    out.append(apply);
                }
            } catch (e) { out.replaceChildren(el("div", { class: "msg bad" }, e.message)); }
        });
        return el("div", { class: "cap-form" }, el("div", { class: "hint" }, "Looks for versions or files left by a registration that was interrupted. Nothing changes until you remove the leftovers."), el("div", { class: "cap-actions" }, btn), out);
    }

    // the discovery CLI's manifest snapshot (skillforge.discovery library snapshot): the server plans the command and queues the job in the Discovery queue
    function manifestPanel(l) {
        const d = DLIBS.find((x) => x.library === l.library || x.library === `runs/${l.library}`) || DLIBS.find((x) => x.library.endsWith(`/${l.library}`));
        const msgBox = el("div", { id: "mg-manifest-msg" }), cmd = el("span", { id: "mg-manifest-cmd" }), queue = el("button", { class: "small primary", type: "button", id: "mg-manifest-queue", disabled: true }, "Create manifest snapshot");
        const origin = el("select", { id: "mg-origin" }, ...(d && d.capability_kind === "predictive" ? d.origins : []).map((o) => el("option", { value: o }, o)));
        const originWrap = el("label", { hidden: !(d && d.capability_kind === "predictive") }, "Origin ", el("small", { class: "hint" }, "one per manifest"), origin);
        const spec = () => ({ tool: "manifest", library: d.library, origin: origin.value });
        let timer = null;
        const plan = () => {
            clearTimeout(timer);
            timer = setTimeout(async () => {
                msgBox.replaceChildren();
                if (!d) { cmd.textContent = ""; queue.disabled = true; msgBox.append(el("div", { class: "msg bad" }, "This library is not listed by the discovery tools, so no snapshot can be planned for it.")); return; }
                try { const p = await api("discovery/tool-plan", spec()); cmd.textContent = p.command; queue.disabled = false; }
                catch (e) { cmd.textContent = ""; queue.disabled = true; msgBox.append(el("div", { class: "msg bad" }, e.message)); }
            }, 150);
        };
        origin.addEventListener("input", plan);
        queue.addEventListener("click", async () => {
            try { const j = await api("discovery/tool", spec()); toast(`Queued manifest job ${j.name} (Discovery queue)`); msgBox.replaceChildren(el("div", { class: "msg ok" }, `Queued ${j.name} in the Discovery queue.`)); }
            catch (e) { msgBox.replaceChildren(el("div", { class: "msg bad" }, e.message)); }
        });
        plan();
        return el("div", { class: "cap-form" }, el("div", { class: "hint" }, "Freezes a manifest snapshot of this library with the discovery CLI, for Hybrid PPO. Capability sets are usually made with Create capability set; this is the equivalent CLI tool. The job runs in the Discovery queue."),
            originWrap,
            el("details", { class: "advanced" }, el("summary", {}, "Technical details: command"), el("div", { class: "cmd" }, el("button", { type: "button", onclick: () => copyText(cmd.textContent) }, "Copy"), cmd)),
            msgBox, el("div", { class: "cap-actions" }, queue));
    }

    // ---- Refine: a section of a registered skill's Overview --------------------------------------------------------------------------------------------

    function refineBox(d) {
        const m = /^lib:(.+):([^:]+):v(\d+)$/.exec(d.id || "");
        if (!m || !d.registered) return null;
        const library = m[1], sid = m[2];
        const cfg = configSelect(), cand = el("input", { type: "text", id: "rf-candidate", placeholder: "runs/<library>/discovery/<run>/candidates/<id>", spellcheck: "false" });
        const out = el("div", { id: "refine-msg" });
        ready.then(() => cfg.replaceChildren(...(OPT ? OPT.configs : []).map((c) => el("option", { value: c }, c))));
        const go = el("button", { class: "small primary", type: "button", id: "refine-go" }, "Evaluate and register as next version");
        go.addEventListener("click", async () => {
            try { const j = await api("capabilities/refine", { library, skill_id: sid, candidate: cand.value, config: cfg.value }); out.replaceChildren(el("div", { class: "msg ok" }, `Queued job ${j.id}. Runs shows its progress.`)); toast(`queued job ${j.id}`); }
            catch (e) { out.replaceChildren(el("div", { class: "msg bad" }, e.message)); }
        });
        return sectionBox("Refine this capability", el("details", { class: "advanced", id: "refine-box" }, el("summary", {}, "Refine and register the next version"),
            el("div", { class: "cap-form" }, el("div", { class: "hint" }, "Evaluates a discovery candidate with the protocol below and registers it as this capability's next version only if the library accepts it. A candidate that fails acceptance is not registered."),
                el("label", {}, "Protocol configuration (re-runs this evaluation)", cfg), el("label", {}, "Candidate directory", cand), el("div", { class: "cap-actions" }, go), out)));
    }

    // ---- dedicated views (they take the whole Skill Library area; Back returns to the catalogue) ---------------------------------------------------

    let VIEW = null;
    const VIEWS = {
        create: { title: "Create capability set", sub: "Freeze versions of one library into a capability set for Hybrid PPO.", render: createView },
        combine: { title: "Combine libraries", sub: "Adopt versions of compatible libraries into one library.", render: combineView },
        fresh: { title: "Create empty library", sub: "A new, empty capability library under runs/.", render: freshView },
        import: { title: "Import library package", sub: "Store a library package as a new library.", render: importView },
        references: { title: "Human-reference capabilities", sub: "Write the hand-written predictive reference capabilities and their manifest.", render: referencesView },
    };

    async function openView(name, opts = {}) {
        const def = VIEWS[name];
        if (!def) return;
        if (!loaded) await ready;
        VIEW = name;
        openKey = null;
        SK().token();
        SK().show(name, false, "view");
        SK().head(def.title, def.sub);
        tabsBar().replaceChildren();
        tabsBar().hidden = true;
        SK().foot(el("button", { class: "small", type: "button", id: "view-back", onclick: () => SK().closeView() }, "← Back to Skill Library"));
        const b = SK().body();
        b.replaceChildren();
        if (!OV) { b.replaceChildren(el("div", { class: "msg bad" }, `Could not load the capability libraries: ${loadError}`)); return; }
        def.render(b, opts);
        SK().loaded();
    }

    // n: the step number badge (Combine libraries); null: none (Create capability set)
    const step = (n, title, ...content) => el("section", { class: "cv-step" }, el("h3", { class: "sub-head" }, n === null ? null : el("span", { class: "cv-num" }, String(n)), title), ...content);

    // -- the version picker shared by Create capability set and Combine libraries: one independent selection (st.sel) per view
    const COLS = [["c-pick", "w-pick", ""], ["", "w-name", "capability"], ["", "w-ver", "version"], ["", "w-origin", "origin"], ["", "w-elig", "eligibility"], ["", "w-status", "status"]];
    const LOCK_KIND = "Reactive and predictive capabilities cannot be combined. Clear the selection to choose the other type.";

    function pickRow(st, lib, skill, v) {
        const key = keyOf(lib.library, skill.skill_id, v.version), ref = `${skill.skill_id}@v${v.version}`, name = v.name || skill.name || skill.skill_id;
        const box = el("input", { type: "checkbox", "aria-label": `select ${name} ${ref} of ${libName(lib)}`, "data-lib": lib.library, "data-kind": lib.kind, "data-usable": v.usable ? "1" : "" });
        box.checked = st.sel.has(key);
        const row = el("tr", { "data-key": key, class: box.checked ? "picked" : "" });
        box.addEventListener("change", () => {
            if (box.checked) st.sel.set(key, { library: lib.library, ref, name, origin: v.origin || "", kind: lib.kind, skill_id: skill.skill_id, version: v.version });
            else st.sel.delete(key);
            row.classList.toggle("picked", box.checked);
            st.changed();
        });
        row.append(el("td", { class: "c-pick" }, box),
            el("td", {}, el("a", { class: "cap-name", href: entryUrl(lib.library, skill.skill_id, v.version), title: `Open ${name} (${ref}) in the Skill Library`, onclick: (ev) => { ev.preventDefault(); SK().openSkill(`lib:${lib.library}:${skill.skill_id}:v${v.version}`); } }, name)),
            el("td", { class: "mono", title: `${ref}\nsha256 ${v.sha256 || "not recorded"}` }, ref), el("td", {}, originBadge(v.origin)), el("td", {}, eligBadge(v, lib.kind)), el("td", {}, verStatusBadge(v)));
        return row;
    }

    function pickTable(st, lib) {
        const items = versionsOf(lib);
        return el("div", { class: "table-wrap" }, el("table", { class: "data cap-tbl sets", "data-lib": lib.library },
            el("colgroup", {}, ...COLS.map(([, w]) => el("col", { class: w }))), el("thead", {}, el("tr", {}, ...COLS.map(([c, , h]) => el("th", c ? { class: c } : {}, h)))),
            el("tbody", {}, ...(items.length ? items.map(({ skill, v }) => pickRow(st, lib, skill, v)) : [el("tr", {}, el("td", { colspan: COLS.length, class: "hint" }, "No capability versions yet."))]))));
    }

    // boxes: unusable versions never; with st.lockKind the other capability type is locked once something is ticked
    function applyLocks(root, st) {
        const kind = st.lockKind && st.sel.size ? [...st.sel.values()][0].kind : null;
        for (const box of root.querySelectorAll("tbody input[type=checkbox]")) {
            const usable = box.dataset.usable === "1", locked = !!kind && box.dataset.kind !== kind;
            box.disabled = !usable || locked;
            box.title = !usable ? "imported and not validated on this machine" : locked ? LOCK_KIND : "";
            box.closest("tr").classList.toggle("locked", locked);
        }
    }

    function clearPicks(root, st) {
        st.sel.clear();
        for (const box of root.querySelectorAll("tbody input[type=checkbox]")) { box.checked = false; box.closest("tr").classList.remove("picked"); }
        st.changed();
    }

    function summaryTable(items, withLibrary) {
        return el("div", { class: "table-wrap" }, el("table", { class: "data compact cap-summary" },
            el("thead", {}, el("tr", {}, ...[withLibrary ? "library" : null, "capability", "version", "origin"].filter(Boolean).map((h) => el("th", {}, h)))),
            el("tbody", {}, ...items.map((x) => el("tr", {}, withLibrary ? el("td", { title: `runs/${x.library}` }, libLabel(x.library)) : null,
                el("td", {}, x.name), el("td", { class: "mono" }, x.ref), el("td", {}, originBadge(x.origin)))))));
    }

    const toggle = (id, label, tip, hidden) => el("div", { class: "cap-toggle", id: `${id}-wrap`, hidden: !!hidden },
        el("label", {}, el("input", { type: "checkbox", class: "switch", role: "switch", id }), ` ${label}`), helpTip(`About ${label}`, tip));

    // -- Create capability set: select library, select capabilities, configure and create
    function createView(b, opts) {
        const st = { sel: new Map(), lockKind: false, changed: () => update() };
        const libs = OV.libraries.filter((l) => versionsOf(l).length);
        const pick = el("select", { id: "cv-lib", "aria-label": "Source library" },
            el("option", { value: "" }, libs.length ? "Choose a library…" : "no library with capability versions"),
            ...libs.map((l) => el("option", { value: l.library, title: libTitle(l) }, `${libName(l)} · ${l.kind}`)));
        const info = el("div", { class: "cv-libinfo", id: "cv-libinfo" });
        const tableHost = el("div", { id: "cv-table" });
        const count = el("span", { class: "count", id: "cv-count" }), clear = el("button", { class: "small", type: "button", id: "cv-clear", disabled: true }, "Clear selection");
        const name = el("input", { type: "text", id: "cv-name", maxlength: "80", placeholder: "for example: escape and lure", spellcheck: "false" });
        const desc = el("input", { type: "text", id: "cv-desc", maxlength: "600", placeholder: "what this set is for", spellcheck: "false" });
        const nonLlm = toggle("cv-non-llm", "Allow non-LLM versions", "Hand-written references, fixtures and other non-LLM versions can only go into a non-production set. Training then needs the explicit non-production opt-in to use it. Off by default: a selection with non-LLM versions cannot be created until you turn this on.", true);
        const mixed = toggle("cv-mixed", "Mix origins on purpose", "Shown because this predictive selection has more than one origin (for example human references with LLM capabilities). Without it such a combination is refused.", true);
        const review = el("div", { id: "cv-review" }), checks = el("ul", { class: "cap-checks", id: "cv-checks", "aria-live": "polite" });
        const build = el("button", { class: "primary", type: "button", id: "cv-build", disabled: true }, "Create capability set"), why = el("span", { class: "cap-why", id: "cv-why" }), out = el("div", { id: "cv-msg" });
        const box = (n) => n.querySelector("input");

        function showLib() {
            const l = byKey(pick.value);
            st.sel.clear();
            info.replaceChildren();
            tableHost.replaceChildren(el("div", { class: "cap-empty" }, "Choose a library to list its capability versions."));
            if (l) {
                const e = eligibility(l);
                info.replaceChildren(el("b", {}, libName(l)), kindBadge(l.kind), el("span", { class: "hint" }, `${plural(nCaps(l), "capability", "capabilities")} · ${plural(nVers(l), "version")} · ${e.production} production, ${e.nonProduction} non-production${e.notUsable ? `, ${e.notUsable} not validated` : ""}`));
                tableHost.replaceChildren(pickTable(st, l));
            }
            update();
        }

        function update() {
            applyLocks(tableHost, st);                                 // versions not validated on this machine can never be ticked
            const items = [...st.sel.values()];
            const nonLlmItems = items.filter((x) => !isLlm(x.origin)), origins = new Set(items.map((x) => x.origin));
            const mixedRelevant = items.some((x) => x.kind === "predictive") && origins.size > 1;
            nonLlm.hidden = !nonLlmItems.length;                       // an authorization only appears when it applies; hidden, it is off, so it is never given unseen
            if (!nonLlmItems.length) box(nonLlm).checked = false;
            mixed.hidden = !mixedRelevant;
            if (!mixedRelevant) box(mixed).checked = false;
            const checksList = [];
            if (nonLlmItems.length && !box(nonLlm).checked) checksList.push(["bad", `Includes non-LLM versions (${[...new Set(nonLlmItems.map((x) => x.origin || "origin not recorded"))].join(", ")}): turn on Allow non-LLM versions to create a non-production set, or untick them.`]);
            if (mixedRelevant && !box(mixed).checked) checksList.push(["bad", `Mixes origins (${[...origins].join(", ")}): turn on Mix origins on purpose to create this combination.`]);
            if (nonLlmItems.length && box(nonLlm).checked) checksList.push(["warn", "Non-production set: Training needs the explicit non-production opt-in to use it."]);
            if (mixedRelevant && box(mixed).checked) checksList.push(["warn", `Mixes origins on purpose (${[...origins].join(", ")}).`]);
            // LLM-discovered predictive capabilities need no authorization, but their set is non-production like every predictive set
            const production = items.length > 0 && items.every((x) => isProd(x.origin, x.kind));
            if (items.length && !nonLlmItems.length && !production) checksList.push(["warn", "Predictive capabilities always form a non-production set: Training needs the explicit non-production opt-in to use it."]);
            if (items.length && !checksList.length) checksList.push(["ok", "Every version is LLM-discovered and from one library: the set is expected to be production."]);
            const blocked = checksList.some(([c]) => c === "bad");
            count.textContent = items.length ? `${items.length} selected` : "";
            clear.disabled = !items.length;
            if (!items.length) review.replaceChildren(el("div", { class: "cap-empty" }, "No capabilities selected yet."));
            else review.replaceChildren(summaryTable(items, false), el("div", { class: "cap-facts" },
                el("span", {}, "Capabilities ", el("b", {}, items.length)),
                el("span", { title: "the five primitive moves plus one action per capability" }, "Hybrid PPO actions ", el("b", {}, PRIMITIVE_ACTIONS + items.length)),
                el("span", {}, "Library ", el("b", {}, libLabel(items[0].library))), setKindBadge(production)));
            checks.replaceChildren(...checkItems(items.length ? checksList : []));
            build.disabled = !items.length || blocked;
            why.textContent = !items.length ? "Select at least one capability version." : blocked ? "Resolve the requirement marked in red to create the set." : "";
        }

        pick.addEventListener("change", showLib);
        clear.addEventListener("click", () => clearPicks(tableHost, st));
        for (const t of [nonLlm, mixed]) box(t).addEventListener("change", update);
        build.addEventListener("click", async () => {
            const items = [...st.sel.values()], n = name.value.trim(), dsc = desc.value.trim();
            build.disabled = true;
            out.replaceChildren(el("div", { class: "msg info" }, "Creating the capability set…"));
            let m;
            try { m = await api("capabilities/manifest", { library: items[0].library, selection: items.map((x) => x.ref), allow_non_llm: box(nonLlm).checked, mixed_origins: box(mixed).checked }); }
            catch (e) { CAP.msg(out, e.message, true); update(); return; }
            let note = null;
            if (n || dsc) {
                try { await api("capsets/meta", { manifest_hash: m.manifest_hash, name: n, description: dsc }); }
                catch (e) { note = `The set was created, but its name and description were not saved: ${e.message}. Add them in its inspector.`; }
            }
            await refreshAll().catch((e) => toast(e.message));
            toast(`Created ${n || "capability set"} ${short(m.manifest_hash)} (${m.action_space_size} actions; ${m.production ? "production" : "non-production"})`);
            if (note) toast(note);
            SK().openSet(m.id || m.manifest_hash);               // the new set opens in the existing capability set inspector
        });

        b.append(
            step(null, "Select library", el("div", { class: "cv-field" }, pick), info),
            step(null, "Select capabilities", el("div", { class: "cv-bar" }, el("span", { class: "hint" }, "A capability set comes from one library. Imported versions stay unusable until validated."), count, el("span", { class: "sk-spacer" }), clear), tableHost),
            step(null, "Configure and create", el("div", { class: "cv-cols" },
                el("div", { class: "cap-form" }, el("label", {}, "Name ", el("span", { class: "hint" }, "(optional)"), name), el("label", {}, "Description ", el("span", { class: "hint" }, "(optional)"), desc), nonLlm, mixed,
                    el("div", { class: "hint" }, "Name and description are labels kept beside the set, never inside its manifest, so its hash is unaffected.")),
                el("div", {}, review, checks, el("div", { class: "cap-actions cap-create" }, build, why), out))));
        if (opts.library && libs.some((l) => l.library === opts.library)) pick.value = opts.library;
        else if (libs.length === 1) pick.value = libs[0].library;
        showLib();
    }

    // -- Combine libraries: versions of compatible libraries into one target library
    function combineView(b, opts) {
        const st = { sel: new Map(), lockKind: true, changed: () => update() };
        const srcHost = el("div", { class: "acc-list", id: "cb-sources" }), summary = el("div", { id: "cb-summary" });
        const count = el("span", { class: "count", id: "cb-count" }), clear = el("button", { class: "small", type: "button", id: "cb-clear", disabled: true }, "Clear selection");
        const target = el("select", { id: "cb-target" }, el("option", { value: "" }, "a new library (recommended)"),
            ...OV.libraries.filter((l) => !l.imported).map((l) => el("option", { value: l.library, title: `runs/${l.library}` }, `${libName(l)} (existing: adds versions to it)`)));
        const newName = el("input", { type: "text", id: "cb-new", placeholder: "combo_...", spellcheck: "false" }), newWrap = el("label", { id: "cb-new-wrap" }, "New library name", newName);
        const freeze = el("div", { class: "cap-toggle" }, el("label", {}, el("input", { type: "checkbox", class: "switch", role: "switch", id: "cb-freeze", checked: true }), " Create a capability set from the result"));
        const nonLlm = toggle("cb-non-llm", "Allow non-LLM versions", "The selection has non-LLM versions, so the capability set made from the result is non-production. Turn this on to allow it.", true);
        const mixed = toggle("cb-mixed", "Mix origins on purpose", "The predictive selection has more than one origin; without this its capability set is refused.", true);
        const checks = el("ul", { class: "cap-checks", id: "cb-checks" }), run = el("button", { class: "primary", type: "button", id: "cb-run", disabled: true }, "Combine libraries");
        const why = el("span", { class: "cap-why", id: "cb-why" }), out = el("div", { id: "cb-msg" });
        const box = (n) => n.querySelector("input");
        const open = new Set(opts.library ? [opts.library] : []);

        for (const l of OV.libraries) {
            if (!versionsOf(l).length) continue;
            const acc = el("details", { class: "acc cap-lib", "data-lib": l.library },
                el("summary", {}, el("h3", { class: "acc-title", title: libTitle(l) }, libName(l)), kindBadge(l.kind), el("span", { class: "acc-meta" }, el("b", {}, nCaps(l)), ` capabilit${nCaps(l) === 1 ? "y" : "ies"}`),
                    l.imported ? badge("", "imported") : null, el("span", { class: "acc-meta acc-sel acc-end", "data-sel": l.library })),
                el("div", { class: "acc-body" }, pickTable(st, l)));
            acc.open = open.has(l.library);
            srcHost.append(acc);
        }
        if (!srcHost.children.length) srcHost.append(el("div", { class: "empty" }, "No library has capability versions to combine yet."));

        function update() {
            applyLocks(srcHost, st);
            const items = [...st.sel.values()];
            const libs = [...new Set(items.map((x) => x.library))], kinds = new Set(items.map((x) => x.kind));
            const nonLlmItems = items.filter((x) => !isLlm(x.origin)), origins = new Set(items.map((x) => x.origin));
            const doFreeze = box(freeze).checked, toNew = target.value === "", nn = newName.value.trim();
            const mixedRelevant = doFreeze && items.some((x) => x.kind === "predictive") && origins.size > 1;
            nonLlm.hidden = !(doFreeze && nonLlmItems.length);
            if (nonLlm.hidden) box(nonLlm).checked = false;
            mixed.hidden = !mixedRelevant;
            if (!mixedRelevant) box(mixed).checked = false;
            newWrap.hidden = !toNew;
            const per = new Map();
            for (const x of items) per.set(x.library, (per.get(x.library) || 0) + 1);
            for (const s of srcHost.querySelectorAll("[data-sel]")) { const n = per.get(s.dataset.sel) || 0; s.textContent = n ? `${n} selected` : ""; }
            count.textContent = items.length ? `${items.length} selected from ${plural(libs.length, "library", "libraries")}` : "";
            clear.disabled = !items.length;
            const tl = byKey(target.value);
            const list = [];
            if (items.length && toNew && !nn) list.push(["bad", "Name the new target library."]);
            if (kinds.size > 1) list.push(["bad", "Reactive and predictive versions cannot be combined into one library."]);
            if (tl && versionsOf(tl).length && items.length && !kinds.has(tl.kind)) list.push(["bad", `${libName(tl)} holds ${tl.kind} capabilities; the selection is ${[...kinds].join("/")}. Reactive and predictive versions are never mixed in one library.`]);
            if (doFreeze && nonLlmItems.length && !box(nonLlm).checked) list.push(["bad", "The selection has non-LLM versions: turn on Allow non-LLM versions for its (non-production) capability set, or turn off Create a capability set."]);
            if (mixedRelevant && !box(mixed).checked) list.push(["bad", "The selection mixes origins: turn on Mix origins on purpose, or turn off Create a capability set."]);
            if (doFreeze && items.length && (nonLlmItems.length ? box(nonLlm).checked : !items.every((x) => isProd(x.origin, x.kind))))
                list.push(["warn", "The capability set made from the result is non-production."]);
            const blocked = list.some(([c]) => c === "bad");
            checks.replaceChildren(...checkItems(list));
            if (!items.length) summary.replaceChildren(el("div", { class: "cap-empty" }, "No versions selected. Tick versions of one or several libraries of the same capability type."));
            else summary.replaceChildren(summaryTable(items, true), el("div", { class: "c-route", id: "cb-route" },
                el("span", {}, "Source ", el("b", {}, libs.map(libLabel).join(", "))), el("span", { class: "arrow" }, "→"),
                el("span", {}, "Target ", el("b", {}, toNew ? (nn ? `new library runs/${nn}` : "a new library (name it below)") : `${libLabel(target.value)} (existing: versions are added)`))));
            run.disabled = !items.length || blocked;
            why.textContent = !items.length ? "Select versions to combine." : blocked ? "Resolve the requirement marked in red to combine." : "";
        }

        clear.addEventListener("click", () => clearPicks(srcHost, st));
        target.addEventListener("change", update);
        newName.addEventListener("input", update);
        for (const t of [box(freeze), box(nonLlm), box(mixed)]) t.addEventListener("change", update);
        run.addEventListener("click", async () => {
            const items = [...st.sel.values()];
            const tgt = target.value ? { library: target.value } : { new: newName.value.trim() };
            run.disabled = true;
            try {
                const r = await api("capabilities/combine", { selection: items.map(({ library, ref }) => ({ library, ref })), target: tgt, freeze: box(freeze).checked, allow_non_llm: box(nonLlm).checked, mixed_origins: box(mixed).checked });
                await refreshAll();
                clearPicks(srcHost, st);
                const mf = r.manifest;
                out.replaceChildren(el("div", { class: "msg ok cap-done" },
                    el("div", {}, el("b", {}, `runs/${r.library}${r.created ? " (new library)" : ""}`), `: ${r.adopted.map((a) => `${a.from} → ${a.to} (${a.action})`).join("; ")}`
                        + (mf ? `; created a ${mf.production ? "production" : "non-production"} capability set` : "")),
                    el("div", { class: "actions" }, el("a", { class: "btn small", id: "cb-open-lib", href: CAP.libUrl(r.library), onclick: (ev) => { ev.preventDefault(); SK().openLibrary(r.library); } }, "Open library"),
                        mf ? el("a", { class: "btn small", id: "cb-open-set", href: setUrl(mf.id), onclick: (ev) => { ev.preventDefault(); SK().openSet(mf.id); } }, "Open capability set") : null,
                        mf ? el("a", { class: "btn small", id: "cb-train", href: trainUrl(mf), title: "Opens Training with this set selected; nothing is queued" }, "Configure training") : null)));
            } catch (e) { CAP.msg(out, e.message, true); }
            update();
        });

        b.append(
            step(1, "Select source versions", el("div", { class: "cv-bar" }, el("span", { class: "hint" }, "Versions of several libraries can be combined if they have the same capability type. Source libraries are only read."), count, el("span", { class: "sk-spacer" }), clear), srcHost),
            step(2, "Choose the target library", el("div", { class: "cap-form cv-cols" }, el("label", {}, "Target library", target), newWrap),
                el("div", { class: "hint" }, "A new library is the default, so no existing library changes. Each version is registered in the target with its own accepted report; its lineage names the original identity (imported_from). A version whose source is already in the target is reused.")),
            step(3, "Review and combine", summary, el("div", { class: "cap-form" }, freeze, nonLlm, mixed), checks, el("div", { class: "cap-actions cap-create" }, run, why), out));
        update();
    }

    function freshView(b) {
        const host = el("div", { id: "fresh-lib" });
        b.append(el("div", { class: "cap-form cv-narrow" }, el("div", { class: "hint" }, "A new, empty capability library under runs/ with its own identity. Target it from Discovery (Advanced settings › Target library) to discover without the old history. Registered versions are never removed."), host));
        WS.freshLibraryForm(host, { noFocus: true, hint: "Name a new, empty library.", onCreated: async (r) => {
            await refreshAll().catch((e) => toast(e.message));
            const key = String(r.runs_relative || r.library || "").replace(/^runs\//, "");          // the overview keys libraries relative to runs/
            if (byKey(key)) SK().openLibrary(key);
        } });
    }

    function importView(b) {
        const out = el("div", { id: "import-lib-msg" }), file = el("input", { type: "file", id: "import-lib-file", accept: ".zip,application/zip", hidden: true });
        const btn = el("button", { class: "primary", type: "button", id: "import-lib-btn" }, "Choose a library package…");
        btn.addEventListener("click", () => file.click());
        file.addEventListener("change", async (ev) => {
            const f = ev.target.files[0];
            ev.target.value = "";
            if (!f) return;
            out.replaceChildren(el("div", { class: "msg info" }, `Importing ${f.name}…`));
            try {
                const res = await fetch("/api/capabilities/import", { method: "POST", body: await f.arrayBuffer() });
                const d = await res.json();
                if (!res.ok) throw new Error(d.error || res.statusText);
                await refreshAll();
                out.replaceChildren(el("div", { class: "msg ok cap-done" }, el("div", {}, `Imported ${d.versions.length} version(s) into runs/${d.library} (${d.status}); ${d.next}`),
                    el("div", { class: "actions" }, el("a", { class: "btn small", id: "import-open", href: CAP.libUrl(d.library), onclick: (ev2) => { ev2.preventDefault(); SK().openLibrary(d.library, "management"); } }, "Open library"))));
            } catch (e) { CAP.msg(out, e.message, true); }
        });
        b.append(el("div", { class: "cap-form cv-narrow" }, el("div", { class: "hint" }, "Stores a package as a new library under runs/_library/libraries/; nothing existing is overwritten. Its versions stay unusable until they are validated here (library › Management › Validate imported versions)."),
            el("div", { class: "cap-actions" }, btn, file), out));
    }

    // the discovery CLI's human-reference capabilities (skillforge.discovery predictive-references): the server plans the command and queues the job
    function referencesView(b) {
        const lib = el("input", { type: "text", id: "rf-library", value: "runs/predictive_library", spellcheck: "false" }), cmd = el("span", { id: "rf-command" }), msgBox = el("div", { id: "rf-msg" });
        const queue = el("button", { class: "primary", type: "button", id: "rf-queue", disabled: true }, "Add reference library to queue");
        const spec = () => ({ tool: "references", library: lib.value });
        let timer = null;
        const plan = () => {
            clearTimeout(timer);
            timer = setTimeout(async () => {
                msgBox.replaceChildren();
                try { const p = await api("discovery/tool-plan", spec()); cmd.textContent = p.command; queue.disabled = false; }
                catch (e) { cmd.textContent = ""; queue.disabled = true; msgBox.append(el("div", { class: "msg bad" }, e.message)); }
            }, 200);
        };
        lib.addEventListener("input", plan);
        queue.addEventListener("click", async () => {
            try { const j = await api("discovery/tool", spec()); toast(`Queued reference library job ${j.name} (Discovery queue)`); msgBox.replaceChildren(el("div", { class: "msg ok" }, `Queued ${j.name} in the Discovery queue.`)); }
            catch (e) { msgBox.replaceChildren(el("div", { class: "msg bad" }, e.message)); }
        });
        b.append(el("div", { class: "cap-form cv-narrow" }, el("div", { class: "hint" }, "Writes the hand-written, human-reference predictive capabilities and their manifest with the discovery CLI: no LLM, no games. They are never presented as discoveries. The job runs in the Discovery queue."),
            el("label", {}, "Target library", lib),
            el("details", { class: "advanced" }, el("summary", {}, "Technical details: command"), el("div", { class: "cmd" }, el("button", { type: "button", id: "rf-copy", onclick: () => copyText(cmd.textContent) }, "Copy"), cmd)),
            msgBox, el("div", { class: "cap-actions" }, queue)));
        plan();
    }

    // the catalogue header's compact "Library actions" menu
    function wireMenu() {
        document.getElementById("create-set")?.addEventListener("click", (ev) => { ev.preventDefault(); openView("create"); });
        const menu = document.getElementById("lib-menu");
        if (!menu) return;
        // The catalogue header scrolls on its own (.sk-head overflow-y: auto), which would clip an absolutely positioned menu and give it a scrollbar.
        // Where the Popover API exists the menu is shown in the top layer instead, at fixed coordinates under its button (right edges aligned).
        const pop = menu.querySelector(".sk-menu-pop"), button = menu.querySelector("summary");
        const usePopover = !!(pop && pop.showPopover);
        const place = () => {
            const r = button.getBoundingClientRect();
            pop.style.top = `${Math.round(r.bottom + 4)}px`;
            pop.style.left = `${Math.round(Math.max(8, Math.min(r.right - pop.offsetWidth, window.innerWidth - pop.offsetWidth - 8)))}px`;
        };
        if (usePopover) {
            pop.setAttribute("popover", "manual");
            menu.addEventListener("toggle", () => {
                if (menu.open) { pop.showPopover(); place(); } else if (pop.matches(":popover-open")) pop.hidePopover();
            });
            // the button moves with the page or the header: close rather than leave the menu floating away from it
            const closeOnMove = (ev) => { if (menu.open && !pop.contains(ev.target)) menu.open = false; };
            window.addEventListener("scroll", closeOnMove, true);
            window.addEventListener("resize", () => { if (menu.open) menu.open = false; });
        }
        for (const b of menu.querySelectorAll("[data-view]")) b.addEventListener("click", () => { menu.open = false; openView(b.dataset.view); });
        document.addEventListener("click", (ev) => { if (menu.open && !menu.contains(ev.target)) menu.open = false; });
        document.addEventListener("keydown", (ev) => { if (ev.key === "Escape" && menu.open) { menu.open = false; menu.querySelector("summary").focus(); } });
    }
    wireMenu();

    return { load, ready: () => ready, isLoaded: () => loaded && !!OV, count: () => (OV ? OV.libraries.length : null), byKey, mount, open, openView, closed, refineBox, current: () => openKey,
             hasView: (v) => !!VIEWS[v] };
})();
