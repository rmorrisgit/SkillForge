// SkillForge Lab, Skill Library > Capability Sets: frozen skill manifests as list rows and details in the page's detail panel (lab/capsets.py, /api/capsets).
// A capability set is a frozen list of exact skill versions that a Hybrid model trains with. Its manifest file and hash are never edited here:
// only an optional display name and description (a sidecar file), archiving and deleting of sets nothing references are changeable.
// Text from manifests and imported packages is untrusted: it is only ever inserted with el()/textContent.

const CapSets = (() => {
    let SETS = [], COUNTS = null, host = null, manage = false, loaded = false, openId = null, sTab = "overview", tick = 0, shown = 100;
    const picked = new Set();
    const q = { search: "", production: "", usage: "", integrity: "", library: "", sort: "name", skill: "" };
    const na = (t = "not recorded") => el("span", { class: "na" }, t);
    const shortHash = (h, n = 12) => (h ? String(h).slice(0, n) : "");

    const byId = (id) => SETS.find((s) => s.id === id) || SETS.find((s) => s.manifest_hash === id);
    const usedCount = (s) => s.used.models.length + s.used.jobs.length + s.used.configs.length;
    const groupOf = (s) => (!s.integrity.ok ? "failed" : s.production ? "registered" : "reference");

    async function load() {
        try {
            const d = await api("capsets");
            SETS = d.sets; COUNTS = d.counts;
            for (const id of [...picked]) if (!SETS.some((s) => s.id === id)) picked.delete(id);
        } catch (e) { SETS = []; COUNTS = null; if (host) host.replaceChildren(el("div", { class: "msg bad" }, `Could not load the capability sets: ${e.message}`)); }
        loaded = true;
        render();
    }

    // ---- toolbar and cards -------------------------------------------------------------------------------------------------------------------------

    function filtered() {
        const words = q.search.trim().toLowerCase().split(/\s+/).filter(Boolean);
        const rows = SETS.filter((s) => {
            if (q.production && String(s.production ? "production" : "non-production") !== q.production) return false;
            if (q.usage === "used" && !usedCount(s)) return false;
            if (q.usage === "unused" && usedCount(s)) return false;
            if (q.usage === "queued" && !s.used.jobs.length) return false;
            if (q.integrity && (q.integrity === "ok") !== s.integrity.ok) return false;
            if (q.library && s.library !== q.library) return false;
            if (q.skill && !s.versions.some((v) => v.split("@")[0] === q.skill)) return false;
            if (words.length) {
                const hay = [s.name, s.description, s.manifest_hash, s.id, s.library, ...s.versions, ...s.skills.map((x) => x.name), ...s.skills.map((x) => x.sha256), ...s.used.models.map((m) => m.display_name || m.name), ...s.used.models.map((m) => m.name)].join(" ").toLowerCase();
                if (!words.every((w) => hay.includes(w))) return false;
            }
            return true;
        });
        const by = { name: (a, b) => a.name.localeCompare(b.name), skills: (a, b) => b.skill_count - a.skill_count || a.name.localeCompare(b.name),
            used: (a, b) => usedCount(b) - usedCount(a) || a.name.localeCompare(b.name), newest: (a, b) => (b.created || 0) - (a.created || 0) };
        return rows.sort(by[q.sort] || by.name);
    }

    function option(value, label, cur) { return el("option", { value, selected: cur === value }, label); }
    function field(label, control, cls = "") { return el("label", { class: cls }, el("span", {}, label), control); }
    function select(key, label, options) {
        const s = el("select", { "aria-label": label }, ...options.map(([v, l]) => option(v, l, q[key])));
        s.addEventListener("input", () => { q[key] = s.value; shown = 100; renderCards(); renderAdv(); });
        return field(label, s);
    }

    function buildToolbar() {
        const search = el("input", { type: "text", id: "cs-search", placeholder: "name, description, skill, hash, model\u2026", spellcheck: "false", autocomplete: "off", value: q.search });
        search.addEventListener("input", () => { q.search = search.value; shown = 100; renderCards(); });
        const libs = [...new Set(SETS.map((s) => s.library))].sort();
        const skills = [...new Set(SETS.flatMap((s) => s.versions.map((v) => v.split("@")[0])))].sort();
        const bar = el("div", { class: "sk-toolbar cs-toolbar", role: "search" },
            field("Search", search, "sk-search"),
            select("production", "Eligibility", [["", "any eligibility"], ["production", "production"], ["non-production", "non-production"]]),
            select("usage", "Use", [["", "any use"], ["used", "used by a model, job or configuration"], ["queued", "named by a queued or running job"], ["unused", "not used"]]),
            select("integrity", "Integrity", [["", "any integrity result"], ["ok", "verified"], ["bad", "check failed"]]),
            select("sort", "Sort by", [["name", "Name"], ["skills", "Most skills"], ["used", "Most used"], ["newest", "Newest"]]));
        const adv = el("details", { class: "advanced sk-adv", id: "cs-adv" }, el("summary", { id: "cs-adv-summary" }, "Advanced filters"),
            el("div", { class: "lib-filters" }, select("library", "Skill library", [["", "any library"], ...libs.map((l) => [l, l])]), select("skill", "Contains skill", [["", "any skill"], ...skills.map((l) => [l, l])])));
        const row = el("div", { class: "sk-toolbar-row" }, el("span", { class: "sk-spacer" }),
            el("button", { class: "small", type: "button", id: "cs-clear", onclick: () => { Object.assign(q, { search: "", production: "", usage: "", integrity: "", library: "", sort: "name", skill: "" }); shown = 100; render(); } }, "Clear filters"));
        return [bar, row, adv];
    }

    function renderAdv() {
        const n = (q.library ? 1 : 0) + (q.skill ? 1 : 0), s = document.getElementById("cs-adv-summary");
        if (s) s.textContent = n ? `Advanced filters (${n} active)` : "Advanced filters";
    }

    function setCard(s) {
        const cb = manage ? el("input", { type: "checkbox", class: "ws-pick cs-pick", checked: picked.has(s.id), "aria-label": `select ${s.name} for archiving or deletion` }) : null;
        const models = s.used.models.length, jobs = s.used.jobs.length, cfgs = s.used.configs.length;
        const useText = models || jobs || cfgs ? [models && `${models} model${models === 1 ? "" : "s"}`, jobs && `${jobs} queued or running job${jobs === 1 ? "" : "s"}`, cfgs && `${cfgs} saved configuration${cfgs === 1 ? "" : "s"}`].filter(Boolean).join(" \u00b7 ") : "not used yet";
        const protectedBadge = manage ? (s.protected ? el("span", { class: "badge protected", title: s.reasons.map(WS.reasonText).join("\n") }, `protected: ${s.reasons[0].label}`)
            : el("span", { class: "badge done", title: "no model, job or configuration names this set; it can be archived or deleted" }, "removable")) : null;
        const meta = [`${s.action_space_size ?? "?"} actions`, shortHash(s.manifest_hash, 12), s.library].join(" \u00b7 ");
        const isSel = s.id === openId;
        const node = el("div", { class: `lib-item sk-row cs-card g-${groupOf(s)}${isSel ? " sel" : ""}${manage && picked.has(s.id) ? " is-selected" : ""}${manage ? (s.protected ? " is-protected" : " is-removable") : ""}`,
            tabindex: 0, role: "button", "data-id": s.id, "data-hash": s.manifest_hash, "aria-current": isSel ? "true" : "false", "aria-label": `${s.name}: show details`, title: [s.description, s.versions.join("\n")].filter(Boolean).join("\n\n") },
            cb,
            el("div", { class: "sk-rmain" },
                el("div", { class: "sk-name" }, el("b", { title: s.name }, s.name), el("span", { class: "tag sk-ver" }, `${s.skill_count} skill${s.skill_count === 1 ? "" : "s"}`)),
                el("div", { class: "sk-rmeta", title: s.versions.join(", ") }, s.versions.join(", ") || "no skills"),
                el("div", { class: "sk-rmeta", title: s.manifest_hash }, meta),
                el("div", { class: "sk-badges" }, el("span", { class: `badge ${s.production ? "done" : "stopped"}`, title: s.production ? "a production set: every skill is a registered, LLM-discovered production skill" : "a non-production set: training with it needs the explicit non-production opt-in" }, s.production ? "production" : "non-production"),
                    el("span", { class: `badge ${usedCount(s) ? "running" : ""}`, title: useText }, usedCount(s) ? "in use" : "unused"),
                    el("span", { class: `badge ${s.integrity.ok ? "done" : "failed"}`, title: s.integrity.checks.map((c) => `${c.ok ? "ok" : "FAILED"}: ${c.text}`).join("\n") }, s.integrity.ok ? "integrity verified" : "integrity check failed"),
                    s.api_compatible ? null : el("span", { class: "badge stopped", title: `skill API ${s.api_version ?? "?"}; this checkout uses ${s.current_api_version}` }, "API differs"),
                    protectedBadge)));
        if (cb) {
            cb.addEventListener("click", (ev) => ev.stopPropagation());
            cb.addEventListener("change", () => { cb.checked ? picked.add(s.id) : picked.delete(s.id); node.classList.toggle("is-selected", cb.checked); renderBulk(); });
        }
        node.addEventListener("click", () => open(s.id));
        node.addEventListener("keydown", (ev) => { if (ev.target === node && (ev.key === "Enter" || ev.key === " ")) { ev.preventDefault(); open(s.id); } });
        return node;
    }

    function renderCards() {
        const rows = filtered();
        const grid = document.getElementById("cs-grid");
        if (!grid) return;
        document.getElementById("cs-count").textContent = `${rows.length} of ${SETS.length}`;
        const keepY = grid.scrollTop;
        if (!SETS.length) grid.replaceChildren(el("div", { class: "empty-state sk-full", id: "sets-empty" }, el("b", {}, "No capability sets yet"),
            el("div", { class: "hint" }, "A capability set freezes exact versions of registered skills, in action order, for Hybrid PPO. Register skills through Discovery first, then choose the versions in Create capability set; the set is frozen under its own hash."),
            el("div", { class: "actions" }, el("a", { class: "btn primary-link", href: "/skills.html?view=create", onclick: (ev) => { ev.preventDefault(); Libs.openView("create"); } }, "Create capability set"), el("a", { class: "btn small", href: "/discovery.html" }, "Discover skills"))));
        else if (!rows.length) grid.replaceChildren(el("div", { class: "empty sk-full" }, "No capability sets match these filters."));
        else grid.replaceChildren(...rows.slice(0, shown).map(setCard), ...(rows.length > shown ? [el("button", { class: "small sk-full", type: "button", onclick: () => { shown += 200; renderCards(); } }, `Show ${Math.min(200, rows.length - shown)} more`)] : []));
        grid.scrollTop = keepY;
        renderBulk();
    }

    function render() {
        if (!host) return;
        if (!loaded) { host.replaceChildren(el("div", { class: "empty" }, "Loading capability sets\u2026")); return; }
        const y = document.getElementById("cs-grid")?.scrollTop || 0;
        const manageBar = el("div", { class: "ws-manage", id: "cs-manage-bar", hidden: !manage },
            el("button", { class: "small", type: "button", id: "cs-select-matching", onclick: () => { for (const s of filtered()) picked.add(s.id); renderCards(); } }, "Select all matching"),
            el("button", { class: "small", type: "button", id: "cs-select-unused", title: "select every matching set that no model, job or configuration names", onclick: () => { for (const s of filtered()) if (!s.protected) picked.add(s.id); renderCards(); } }, "Select all unused"),
            el("button", { class: "small", type: "button", id: "cs-select-none", onclick: () => { picked.clear(); renderCards(); } }, "Deselect all"),
            el("span", { class: "hint" }, `${COUNTS ? COUNTS.in_use : 0} of ${SETS.length} sets are protected because something uses them. A frozen set can only be archived or deleted when nothing does.`));
        const bulk = el("div", { class: "sk-bulk", id: "cs-bulk", hidden: true, role: "region", "aria-label": "selected capability sets" },
            el("span", { class: "sk-bulk-count", id: "cs-count-sel" }, "0 selected"), el("span", { class: "sk-spacer" }),
            el("button", { class: "small", type: "button", id: "cs-archive", onclick: () => preview("archive") }, "Archive\u2026"),
            el("button", { class: "small danger", type: "button", id: "cs-delete", onclick: () => preview("delete") }, "Permanent delete\u2026"),
            el("button", { class: "small", type: "button", id: "cs-clear-sel", onclick: () => { picked.clear(); renderCards(); } }, "Clear selection"));
        host.replaceChildren(
            ...buildToolbar(), manageBar,
            el("div", { class: "sk-legend hint" }, el("span", {}, el("i", { class: "dot g-registered" }), "production"), el("span", {}, el("i", { class: "dot g-reference" }), "non-production"), el("span", {}, el("i", { class: "dot g-failed" }), "integrity check failed"),
                el("span", { class: "right-count" }, el("span", { id: "cs-count" }, ""))),
            el("div", { class: "sk-results", id: "cs-grid" }), bulk);
        renderCards();
        renderAdv();
        const g = document.getElementById("cs-grid");
        if (g) g.scrollTop = y;
    }

    function renderBulk() {
        const bar = document.getElementById("cs-bulk");
        if (!bar) return;
        const ids = [...picked], prot = ids.filter((id) => byId(id)?.protected).length;
        bar.hidden = !manage || !ids.length;
        document.getElementById("cs-count-sel").textContent = `${ids.length} selected${prot ? ` (${prot} in use: ${prot > 1 ? "they" : "it"} will be skipped)` : ""}`;
    }

    function setManage(on) { manage = on; if (loaded) render(); }

    function preview(action) {
        WS.preview(action, { ids: [...picked] }, { base: "capsets", entriesLabel: "Skills", onDone: async () => { picked.clear(); await refreshAll(); } });
    }

    async function refreshAll() {
        await load();
        if (window.SKM) window.SKM.afterSets();
    }

    // ---- the details (shown in the detail panel of skills.html) -------------------------------------------------------------------------------------------------------------------------

    const SET_TABS = [["overview", "Overview"], ["skills", "Skills"], ["actions", "Action map"], ["used", "Used by"], ["integrity", "Integrity"]];
    const SK = () => window.SKM;

    async function open(id, tabName, quiet) {
        const s = byId(id);
        if (!s) { toast(`Capability set ${id} was not found`); return; }
        openId = s.id;
        if (tabName) sTab = tabName;
        const my = SK().token();
        SK().head(s.name, "", el("span", { class: `badge ${s.production ? "done" : "stopped"}` }, s.production ? "production" : "non-production"), el("span", { class: `badge ${s.integrity.ok ? "done" : "failed"}` }, s.integrity.ok ? "integrity verified" : "integrity check failed"));
        renderTabs(null);
        SK().foot();
        SK().body().replaceChildren(el("div", { class: "empty" }, "Loading\u2026"));
        SK().show(s.id, quiet);
        document.querySelectorAll("#cs-grid .cs-card").forEach((c) => { const on = c.dataset.id === s.id; c.classList.toggle("sel", on); c.setAttribute("aria-current", String(on)); });
        try {
            const d = await api("capsets/detail?id=" + encodeURIComponent(s.id));
            if (my !== SK().current()) return;
            renderDetail(d);
        } catch (e) { if (my === SK().current()) SK().body().replaceChildren(el("div", { class: "msg bad" }, e.message)); }
    }

    function renderTabs(d) {
        const bar = document.getElementById("sk-m-tabs");
        bar.hidden = false;
        bar.replaceChildren(...SET_TABS.map(([k, label]) => el("button", { class: `small chip-btn${sTab === k ? " on" : ""}`, type: "button", role: "tab", "aria-selected": String(sTab === k), "data-tab": k,
            onclick: () => { sTab = k; renderTabs(d); if (d) renderBody(d); } }, label)));
    }

    function renderDetail(d) {
        const s = byId(d.id) || d;
        SK().head(d.name, d.description || "", el("span", { class: `badge ${d.production ? "done" : "stopped"}` }, d.production ? "production" : "non-production"),
            el("span", { class: `badge ${d.integrity.ok ? "done" : "failed"}` }, d.integrity.ok ? "integrity verified" : "integrity check failed"), el("span", { class: `badge ${d.in_use ? "running" : ""}` }, d.in_use ? "in use" : "unused"));
        renderTabs(d);
        const why = d.bundled ? "A bundled set is tracked in capabilities/ and read-only here." : d.in_use ? `Cannot be archived or deleted: ${d.reasons.length} reference${d.reasons.length === 1 ? "" : "s"} (see Used by).` : "";
        const warn = [d.integrity.ok ? "" : "Its integrity check failed: do not train with it.", d.api_compatible ? "" : `Skill API ${d.api_version ?? "?"}; this checkout uses ${d.current_api_version}.`, d.production ? "" : "Non-production: Training applies the explicit non-production opt-in."].filter(Boolean).join(" ");
        const train = el("a", { class: "btn primary-link cs-configure", id: "cs-train", href: d.training_url, "aria-label": `Configure training with ${d.name}: opens Training with this capability set loaded. Nothing is started.`,
            title: `Opens Training with this capability set selected; Training runs its own compatibility checks. Nothing is queued or started.${warn ? " " + warn : ""}` }, "Configure training");
        const arch = el("button", { class: "small", type: "button", id: "cs-m-archive", disabled: d.in_use || d.bundled, title: why || "Move this unused set to the archive (reversible)",
            onclick: () => WS.preview("archive", { ids: [d.id] }, { base: "capsets", entriesLabel: "Skills", onDone: async () => { SK().close(); await refreshAll(); } }) }, "Archive\u2026");
        const del = el("button", { class: "small danger", type: "button", id: "cs-m-delete", disabled: d.in_use || d.bundled, title: why || "Delete this unused set permanently (needs a typed confirmation)",
            onclick: () => WS.preview("delete", { ids: [d.id] }, { base: "capsets", entriesLabel: "Skills", onDone: async () => { SK().close(); await refreshAll(); } }) }, "Permanent delete\u2026");
        SK().foot(train, arch, del);
        renderBody(d);
        if (SK().loaded) SK().loaded();
    }

    function renderBody(d) {
        const body = SK().body();
        body.scrollTop = 0;
        const make = { overview, skills: skillsTab, actions: actionTab, used: usedTab, integrity: integrityTab }[sTab];
        body.replaceChildren(el("div", { id: "tab-body" }, make(d)));
    }

    function overview(d) {
        const name = el("input", { type: "text", id: "cs-name", maxlength: 80, value: d.custom_name ? d.name : "", placeholder: "optional display name", spellcheck: "false" });
        const desc = el("textarea", { id: "cs-desc", maxlength: 600, rows: 3, placeholder: "optional description", spellcheck: "false" }, d.description || "");
        const msg = el("div", { id: "cs-meta-msg" });
        const save = el("button", { class: "small", type: "button", id: "cs-save-meta", onclick: async () => {
            msg.replaceChildren();
            try { await api("capsets/meta", { manifest_hash: d.manifest_hash, name: name.value, description: desc.value }); await load(); msg.replaceChildren(el("div", { class: "msg ok" }, "Saved. The frozen set and its hash were not changed.")); open(d.id); }
            catch (e) { msg.replaceChildren(el("div", { class: "msg bad" }, e.message)); }
        } }, "Save name and description");
        const elig = d.eligibility;
        return el("div", {},
            sectionBox("Name and description", el("div", { class: "cs-meta" }, field("Display name", name), field("Description", desc)), el("div", { class: "actions" }, save), msg,
                el("div", { class: "hint" }, "Labels only. They are stored beside the set (runs/_lab/capability_set_names.json) and never enter the manifest, so its hash is unaffected. Leave both empty to go back to the automatic name.")),
            sectionBox("Identity", kvTable([["Manifest identifier", el("span", { class: "mono" }, d.id)], ["Manifest hash (sha256, full)", el("span", { class: "mono" }, d.manifest_hash)], ["File", el("span", { class: "mono" }, `runs/${d.file}`)],
                ["File sha256", d.file_sha256 ? el("span", { class: "mono" }, d.file_sha256) : null], ["Skill library", d.library], ["Skills", `${d.skill_count} (${d.versions.join(", ")})`], ["Action space", d.action_space_size ? `${d.action_space_size} actions (${d.n_primitive} primitive)` : null]])),
            sectionBox("Production eligibility", kvTable([["Production set", d.production ? "yes" : "no"], ["Why", elig.reason], ["Tier", d.tier]]),
                d.production ? null : el("div", { class: "hint" }, "Training with a non-production set needs the explicit non-production opt-in (Training sets it for you when you use this set).")),
            sectionBox("Compatibility", kvTable([["Environment", `${d.environment.label} (${d.environment.source})`], ["Skill API version", `${d.api_version ?? "not recorded"}${d.api_compatible ? " (matches this checkout)" : ` (this checkout uses ${d.current_api_version}: models trained with this set may not load)`}`],
                ["Language", d.language], ["Skill information", d.skill_information]])),
            sectionBox("Frozen", el("div", { class: "hint" }, d.immutable)));
    }

    function skillsTab(d) {
        return sectionBox("Included skills and exact versions", el("div", { class: "table-wrap" }, el("table", { class: "data compact" },
            el("thead", {}, el("tr", {}, ["action", "skill", "version", "source hash (sha256)", "origin", "library status", "check"].map((h) => el("th", {}, h)))),
            el("tbody", {}, d.skills.map((s) => el("tr", {}, el("td", { class: "num" }, s.action_index), el("td", {}, s.entry_id ? el("a", { href: `/skills.html?id=${encodeURIComponent(s.entry_id)}`, onclick: (ev) => { ev.preventDefault(); SK().openSkill(s.entry_id); } }, s.name || s.skill_id) : (s.name || s.skill_id)),
                el("td", {}, `v${s.version}`), el("td", { class: "mono" }, s.sha256), el("td", {}, s.origin), el("td", {}, s.entry_status ? statusBadge(s.entry_status, SK().statuses()) : "\u2014"), el("td", { class: "hint" }, s.check)))))));
    }

    function actionTab(d) {
        return sectionBox("Complete action map", el("div", { class: "hint" }, "Indices 0\u2013" + ((d.n_primitive ?? 5) - 1) + " are primitive moves; each skill then has one more action, in this fixed order. A different order is a different set."),
            el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, ["action", "kind", "name"].map((h) => el("th", {}, h)))),
                el("tbody", {}, d.action_map.map((a) => el("tr", {}, el("td", { class: "num" }, a.index), el("td", {}, a.kind), el("td", { class: "mono" }, a.name))))));
    }

    function usedTab(d) {
        const u = d.used;
        const nodes = [];
        nodes.push(d.in_use ? el("div", { class: "msg warn" }, "Something uses this set, so it is protected: it cannot be archived or deleted, and nothing here changes it.") : el("div", { class: "msg info" }, "No model, queued job or saved configuration names this set. It can be archived or deleted."));
        nodes.push(sectionBox(`Models trained with it (${u.models.length})`, u.models.length ? el("table", { class: "data compact" }, el("tbody", {}, u.models.map((m) =>
            el("tr", {}, el("td", {}, el("a", { href: `/library.html?id=${encodeURIComponent(m.id)}`, title: m.name }, m.display_name || m.name)), el("td", { class: "hint" }, m.source), el("td", { class: "hint" }, m.status || ""))))) : el("div", { class: "hint" }, "none")));
        nodes.push(sectionBox(`Queued or running jobs (${u.jobs.length})`, u.jobs.length ? el("table", { class: "data compact" }, el("tbody", {}, u.jobs.map((j) => el("tr", {}, el("td", {}, j.name), el("td", { class: "hint" }, j.kind), el("td", {}, j.status))))) : el("div", { class: "hint" }, "none")));
        nodes.push(sectionBox(`Saved or bundled training configurations (${u.configs.length})`, u.configs.length ? el("div", {}, u.configs.map((c) => el("div", { class: "mono" }, c))) : el("div", { class: "hint" }, "none")));
        return el("div", {}, nodes);
    }

    function integrityTab(d) {
        return el("div", {}, el("div", { class: `msg ${d.integrity.ok ? "ok" : "bad"}` }, d.integrity.ok ? "Every check passed." : "At least one check failed. A set that fails its hash check was edited or damaged after it was frozen; do not train with it."),
            el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, ["check", "result", "detail"].map((h) => el("th", {}, h)))),
                el("tbody", {}, d.integrity.checks.map((c) => el("tr", {}, el("td", {}, c.check), el("td", {}, el("span", { class: `badge ${c.ok ? "done" : "failed"}` }, c.ok ? "passed" : "failed")), el("td", { class: "hint" }, c.text))))),
            el("div", { class: "hint", style: "margin-top:8px" }, "Checks recompute the manifest hash from its contents, compare the file name with it, check the action space, and compare each skill's recorded hash with its library record and stored source. Nothing is repaired."));
    }

    // ---- archived capability sets ------------------------------------------------------------------------------------------------------------------

    async function archivedPanel(box, onChange) {
        box.replaceChildren(el("div", { class: "empty" }, "Loading\u2026"));
        let a;
        try { a = await api("capsets/archived"); } catch (e) { box.replaceChildren(el("div", { class: "msg bad" }, e.message)); return; }
        const reload = () => { archivedPanel(box, onChange); refreshAll(); if (onChange) onChange(); };
        const nodes = [el("h3", { class: "cs-arch-title sub-head" }, "Archived capability sets"),
            el("div", { class: "hint" }, `${a.archived_items} set(s), ${WS.size(a.bytes)} archived under runs/_archive/workspace/capability_sets/. Archived sets are left out of Training and the catalogue. Restoring moves the unchanged file back where it was.`)];
        if (!a.archives.length) nodes.push(el("div", { class: "empty" }, "No capability set has been archived."));
        for (const x of a.archives) {
            const live = x.items.filter((i) => i.status === "archived");
            nodes.push(el("div", { class: "ws-archive", "data-archive": x.archive_id },
                el("div", { class: "t" }, el("b", { class: "mono" }, x.archive_id), " ", el("span", { class: `badge ${x.status === "archived" ? "done" : "stopped"}` }, x.status), el("span", { class: "hint" }, ` ${x.created} \u00b7 ${x.items.length} set(s)${x.note ? " \u00b7 " + x.note : ""}`),
                    el("span", { class: "right" }, live.length ? el("button", { class: "small", type: "button", onclick: () => WS.preview("restore", { ids: live.map((i) => i.id) }, { base: "capsets", entriesLabel: "Skills", onDone: reload }) }, `Restore all (${live.length})`) : null)),
                el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, ["set", "hash", "kind", "size", "original path", "now", ""].map((h) => el("th", {}, h)))),
                    el("tbody", {}, x.items.map((it) => el("tr", {}, el("td", {}, it.name || it.label), el("td", { class: "mono hint" }, shortHash(it.manifest_hash, 12)), el("td", {}, it.production ? "production" : "non-production"), el("td", { class: "num" }, WS.size(it.bytes)),
                        el("td", { class: "mono hint" }, `runs/${it.original}`), el("td", {}, el("span", { class: `badge ${it.status === "archived" ? "done" : "stopped"}` }, it.status), it.status === "archived" && !it.present ? el("span", { class: "badge failed" }, "file missing") : null),
                        el("td", {}, it.status === "archived" ? el("div", { class: "actions" }, el("button", { class: "small", type: "button", onclick: () => WS.preview("restore", { ids: [it.id] }, { base: "capsets", entriesLabel: "Skills", onDone: reload }) }, "Restore"),
                            el("button", { class: "small danger", type: "button", disabled: it.in_use, title: it.in_use ? "a model, job or configuration names this set" : "", onclick: () => WS.preview("delete", { ids: [it.id] }, { base: "capsets", entriesLabel: "Skills", onDone: reload }) }, "Delete\u2026")) : null)))))));
        }
        box.replaceChildren(...nodes);
    }

    const getState = () => ({ q: { ...q }, shown });
    const setState = (st) => { if (st && st.q) { for (const k of Object.keys(q)) if (typeof st.q[k] === "string") q[k] = st.q[k]; shown = st.shown || 100; } };
    return { mount(h) { host = h; render(); }, getState, setState, load, render, open, setManage, archivedPanel, byId, sets: () => SETS, counts: () => COUNTS, isLoaded: () => loaded,
        closed() { openId = null; document.querySelectorAll("#cs-grid .cs-card").forEach((c) => c.classList.remove("sel")); } };
})();
