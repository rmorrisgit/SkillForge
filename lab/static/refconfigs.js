// Discovery page, "Reference configurations": PPO-relative evaluation configurations that use your own trained reference models
// (lab/reference_configs.py). The server copies a protocol template, pins the chosen models by sha256, validates the result with the
// discovery package and freezes its protocol with the discovery CLI; this page only collects the choices and shows the results.
(function () {
    let DATA = null;                 // /api/discovery/refconfigs
    let planSeq = 0, planTimer = null, lastPlan = null;
    let freezeWanted = true;          // the "Freeze its protocol" choice, kept while a predictive template disables the box

    const short = (h, n = 12) => (h ? String(h).slice(0, n) : "—");
    const template = () => DATA?.templates.find((t) => t.file === $("rc-template").value);
    const compatible = () => (DATA?.candidates || []).filter((c) => c.compatible);
    const badge = (cls, text, title) => el("span", { class: `badge ${cls}`, title: title || null }, text);
    const steps = (v) => (typeof fmt !== "undefined" ? fmt.steps(v) : String(v ?? "—"));
    const modelLabel = (c) => `${c.run} · ${c.class} · ${c.objective || "?"} reward · ${steps(c.timesteps)} steps · seed ${c.seed ?? "—"}${c.source === "imported" ? " · imported" : ""}`;

    function choices() {
        return [...document.querySelectorAll("#rc-slots select[data-slot]")].map((s) => ({ name: s.dataset.slot, run: s.value })).filter((r) => r.run);
    }

    function body() {
        return { template: $("rc-template").value, name: $("rc-name").value.trim(), description: $("rc-description").value.trim(),
                 references: choices(), freeze: $("rc-freeze").checked && !$("rc-freeze").disabled };
    }

    // ---- new configuration --------------------------------------------------------------------------------------------------

    function fillTemplates(keep) {
        const sel = $("rc-template"), cur = keep ?? sel.value;
        sel.replaceChildren(...DATA.templates.map((t) => el("option", { value: t.file },
            `${t.file.replace(/^configs\//, "")} · ${t.protocol_label}${t.references_status === "ready" ? "" : " · its own references are not on this machine"}`)));
        if (DATA.templates.some((t) => t.file === cur)) sel.value = cur;
        showTemplate();
    }

    function showTemplate() {
        const t = template();
        if (!t) {
            $("rc-template-help").textContent = "No protocol template with PPO reference policies is in configs/.";
            $("rc-slots").replaceChildren();
            return;
        }
        $("rc-template-help").textContent = `${t.label} ${t.capability_kind === "predictive" ? "Predictive capabilities." : "Reactive skills."}`;
        const models = compatible();
        const prev = Object.fromEntries(choices().map((r) => [r.name, r.run]));
        $("rc-slots").replaceChildren(...t.slots.map((s, i) => el("div", { class: "row", style: "align-items:flex-end" },
            el("label", { class: "field" },
                el("span", { class: "lbl" }, `${s.name}${s.primary ? " (primary reference)" : " (secondary reference)"}`,
                    el("small", {}, `template: ${s.template_run}${s.note ? " · " + s.note : ""}`)),
                el("select", { "data-slot": s.name, onchange: schedulePlan },
                    el("option", { value: "" }, s.primary ? "choose a trained Standard PPO model" : "leave out this reference"),
                    ...models.map((c) => el("option", { value: c.run, selected: prev[s.name] === c.run }, modelLabel(c))))))));
        const other = (DATA.candidates || []).filter((c) => !c.compatible);
        $("rc-models-note").replaceChildren(
            models.length ? "" : el("div", { class: "empty-state", id: "rc-no-models" },
                el("b", {}, "No trained Standard PPO model yet. "),
                "A reference is a finished Standard PPO run in this workspace, or an imported model package that carries its weights. ",
                el("a", { class: "btn small", href: "/experiments.html" }, "Train a reference model"), " ",
                el("a", { class: "btn small", href: "/library.html" }, "Import a model with weights")),
            other.length ? el("div", {}, `${other.length} other model${other.length === 1 ? " is" : "s are"} not offered: ${DATA.reference_role}`) : "");
        const fz = $("rc-freeze");
        fz.disabled = !t.freezable;
        fz.checked = t.freezable && freezeWanted;                // a predictive template turns it off; a reactive one restores your choice
        $("rc-freeze-label").textContent = t.freezable ? `Freeze its protocol after saving (${DATA.naming.protocol.replace("<name>", $("rc-name").value.trim() || "<name>")})`
            : `Not frozen: ${t.freeze_note}`;
        schedulePlan();
    }

    function schedulePlan() {
        clearTimeout(planTimer);
        $("rc-save").disabled = true;
        planTimer = setTimeout(check, 350);
    }

    async function check() {
        const seq = ++planSeq, b = body();
        const t = template();
        if (t?.freezable) $("rc-freeze-label").textContent = `Freeze its protocol after saving (${DATA.naming.protocol.replace("<name>", b.name || "<name>")})`;
        if (!b.name && !b.references.length) { $("rc-preview").replaceChildren(); $("rc-status").textContent = "choose a name and the reference models"; return; }
        $("rc-status").textContent = "checking… (the model checksums are computed on the server)";
        let p;
        try { p = await api("discovery/refconfigs/plan", b); }
        catch (e) { if (seq === planSeq) { $("rc-status").textContent = ""; $("rc-preview").replaceChildren(el("div", { class: "msg bad" }, e.message)); } return; }
        if (seq !== planSeq) return;
        lastPlan = p;
        $("rc-save").disabled = !p.ok;
        $("rc-status").textContent = p.ok ? "ready to save" : "";
        const refs = p.references?.length ? el("table", { class: "data compact", id: "rc-ref-table" },
            el("thead", {}, el("tr", {}, ...["reference", "model", "class", "reward", "steps", "seed", "model sha256 (pinned)"].map((h) => el("th", {}, h)))),
            el("tbody", {}, ...p.references.map((r) => el("tr", {}, el("td", {}, r.name), el("td", { class: "mono" }, r.run), el("td", {}, r.class),
                el("td", {}, r.objective || "—"), el("td", {}, steps(r.timesteps)), el("td", {}, r.seed ?? "—"), el("td", { class: "mono", "data-sha": r.sha256 }, r.sha256))))) : null;
        $("rc-preview").replaceChildren(
            ...(p.errors || []).map((e) => el("div", { class: "msg bad" }, e)),
            ...(p.warnings || []).map((w) => el("div", { class: "msg warn" }, w)),
            el("div", { class: "info-grid" },
                el("div", {}, el("b", {}, "Writes "), el("span", { class: "mono", id: "rc-target" }, p.file || "—"),
                    b.freeze ? el("div", {}, "and freezes ", el("span", { class: "mono" }, p.protocol_file)) : null),
                el("div", {}, el("b", {}, "Protocol hash "), el("span", { class: "mono", id: "rc-hash" }, p.protocol_hash || "after the checks pass"),
                    el("div", { class: "hint" }, `template's protocol: ${short(p.template_protocol_hash, 16)} (a different protocol)`))),
            refs);
    }

    async function save() {
        if (!lastPlan?.ok) return;
        $("rc-save").disabled = true;
        $("rc-status").textContent = $("rc-freeze").checked && !$("rc-freeze").disabled ? "saving and freezing the protocol (runs the discovery CLI)…" : "saving…";
        let r;
        try { r = await api("discovery/refconfigs/save", body()); }
        catch (e) { $("rc-status").textContent = ""; $("rc-preview").prepend(el("div", { class: "msg bad" }, e.message)); schedulePlan(); return; }
        const fz = r.frozen;
        $("rc-status").textContent = "";
        $("rc-preview").replaceChildren(el("div", { class: "msg ok", id: "rc-saved" }, el("b", {}, "Saved "), el("span", { class: "mono" }, r.saved),
            ` · protocol ${r.protocol_hash}`,
            fz ? el("div", { class: fz.ok ? "" : "warn-text" }, fz.ok ? `Frozen: ${fz.file} (${fz.protocol_hash})` : `Not frozen: ${fz.message}${fz.output ? " · " + fz.output : ""}`) : null,
            el("div", { class: "actions", style: "margin-top:6px" },
                el("button", { class: "small primary", type: "button", onclick: () => use(r.saved, fz?.ok ? fz.file : "") }, "Use in a discovery run"))));
        $("rc-name").value = "";
        $("rc-description").value = "";
        await load();
        document.dispatchEvent(new CustomEvent("sf:refconfigs-changed"));
    }

    // ---- lists ---------------------------------------------------------------------------------------------------------------

    function use(file, protocolFile) {
        document.dispatchEvent(new CustomEvent("sf:use-config", { detail: { file, protocol_file: protocolFile || "" } }));
    }

    async function freeze(file, button) {
        button.disabled = true;
        button.textContent = "freezing…";
        try {
            const r = await api("discovery/refconfigs/freeze", { config: file });
            toast(r.ok ? `frozen: ${r.file}` : `not frozen: ${r.message}`);
        } catch (e) { toast(e.message); }
        await load();
        document.dispatchEvent(new CustomEvent("sf:refconfigs-changed"));
    }

    const FROZEN = { frozen: ["done", "frozen"], not_frozen: ["", "not frozen"], frozen_differs: ["failed", "frozen file differs"] };

    function renderMine() {
        const rows = DATA.configs;
        if (!rows.length) {
            $("rc-mine").replaceChildren(el("div", { class: "empty-state", id: "rc-mine-empty" }, el("b", {}, "No configurations of your own yet. "),
                "Create one on New configuration from a protocol template and your own reference models."));
            return;
        }
        $("rc-mine").replaceChildren(el("table", { class: "data compact", id: "rc-mine-table" },
            el("thead", {}, el("tr", {}, ...["configuration", "template", "protocol", "references", "frozen protocol", ""].map((h) => el("th", {}, h)))),
            el("tbody", {}, ...rows.map((c) => {
                const [cls, label] = FROZEN[c.frozen] || ["", c.frozen || "—"];
                const canFreeze = !c.error && c.freezable && c.ready && c.frozen === "not_frozen";
                const fb = canFreeze ? el("button", { class: "small", type: "button" }, "Freeze protocol") : null;
                if (fb) fb.addEventListener("click", () => freeze(c.file, fb));
                return el("tr", { "data-file": c.file },
                    el("td", {}, el("div", { class: "mono" }, c.file), el("div", { class: "hint" }, c.label), c.lab_created ? null : el("div", { class: "hint" }, "not written by the Lab")),
                    el("td", { class: "mono" }, c.template || "—"),
                    el("td", {}, c.error ? el("span", { class: "warn-text" }, c.error) : [c.protocol_label || c.protocol, el("div", { class: "mono hint" }, c.protocol_hash)]),
                    el("td", {}, ...(c.references || []).map((r) => el("div", {}, badge(r.status === "present" ? "done" : "failed", r.status, r.text), " ",
                        el("span", { class: "mono" }, `${r.name}: ${r.run} · ${short(r.sha256)}`)))),
                    el("td", {}, c.freezable ? [badge(cls, label), c.frozen !== "not_frozen" ? el("div", { class: "mono hint" }, c.protocol_file) : null]
                        : el("span", { class: "hint", title: c.freeze_note }, "not used by predictive protocols")),
                    el("td", {}, el("div", { class: "actions" }, fb,
                        c.error ? null : el("button", { class: "small", type: "button", onclick: () => use(c.file, c.frozen === "frozen" ? c.protocol_file : "") }, "Use in a discovery run"))));
            }))));
    }

    function renderTemplates() {
        $("rc-templates").replaceChildren(
            el("div", { class: "hint", style: "margin-bottom:6px" }, "Shipped configurations with a PPO-relative protocol. They are read only: a configuration of your own copies one and replaces only its reference models."),
            el("table", { class: "data compact", id: "rc-templates-table" },
                el("thead", {}, el("tr", {}, ...["template", "protocol", "reference slots", "its own references", "protocol hash"].map((h) => el("th", {}, h)))),
                el("tbody", {}, ...DATA.templates.map((t) => el("tr", { "data-file": t.file },
                    el("td", {}, el("div", { class: "mono" }, t.file), el("div", { class: "hint" }, t.label)),
                    el("td", {}, t.protocol_label, el("div", { class: "hint" }, t.capability_kind)),
                    el("td", {}, ...t.slots.map((s) => el("div", { class: "mono" }, `${s.name}${s.primary ? " (primary)" : ""}: ${s.template_run}`))),
                    el("td", {}, badge(t.references_status === "ready" ? "done" : "failed", t.references_status === "ready" ? "present" : "not on this machine", t.references_label)),
                    el("td", { class: "mono" }, t.protocol_hash))))));
    }

    function renderFrozen() {
        const rows = DATA.frozen;
        $("rc-frozen").replaceChildren(
            el("div", { class: "hint", style: "margin-bottom:6px" }, "Frozen protocol files under runs/ (written by the discovery CLI's protocol command). A discovery run given one refuses to start unless its settings hash to it. They are never overwritten."),
            rows.length ? el("table", { class: "data compact", id: "rc-frozen-table" },
                el("thead", {}, el("tr", {}, ...["frozen protocol", "hash", "mode", "references", "configurations with this hash"].map((h) => el("th", {}, h)))),
                el("tbody", {}, ...rows.map((f) => el("tr", { "data-file": f.file },
                    el("td", {}, el("div", { class: "mono" }, f.file), el("div", { class: "hint" }, f.created_here ? `frozen in the Lab · ${f.modified}` : `research or command line · ${f.modified}`)),
                    el("td", { class: "mono" }, f.protocol_hash || "—"), el("td", {}, f.mode || "—"),
                    el("td", {}, ...(f.references || []).map((r) => el("div", { class: "mono" }, `${r.name}: ${r.run} · ${short(r.model_sha256)}`))),
                    el("td", {}, f.matches.length ? f.matches.map((m) => el("div", { class: "mono" }, m)) : el("span", { class: "hint" }, "no current configuration"))))))
                : el("div", { class: "empty-state", id: "rc-frozen-empty" }, "No frozen protocols yet. Saving a reactive configuration with “Freeze its protocol” writes one."));
    }

    async function load() {
        try { DATA = await api("discovery/refconfigs"); }
        catch (e) { $("rc-preview").replaceChildren(el("div", { class: "msg bad" }, `Reference configurations unavailable: ${e.message}`)); return; }
        $("rc-counts").textContent = `${DATA.templates.length} template${DATA.templates.length === 1 ? "" : "s"} · ${DATA.configs.length} of yours · ${DATA.frozen.length} frozen`;
        $("rc-name-help").textContent = DATA.naming.help;
        fillTemplates();
        renderMine();
        renderTemplates();
        renderFrozen();
        window.SFShell?.refreshCounts?.();
    }

    function start() {
        if (!$("refcfg")) return;
        $("rc-template").addEventListener("change", showTemplate);
        for (const id of ["rc-name", "rc-description"]) $(id).addEventListener("input", schedulePlan);
        $("rc-freeze").addEventListener("change", () => { freezeWanted = $("rc-freeze").checked; schedulePlan(); });
        $("rc-check").addEventListener("click", check);
        $("rc-save").addEventListener("click", save);
        load();
    }

    start();
})();
