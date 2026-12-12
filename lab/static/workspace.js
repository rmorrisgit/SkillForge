// SkillForge Lab: workspace management shared by the Library (Skills), Discovery, Capabilities and Runs pages (lab/workspace.py, /api/workspace/*).
// Every change goes through a preview: the server lists what would move or be removed, what is protected and why, the files and their size, and
// a plan id. Archiving is reversible (Archived tab); permanent deletion also needs the typed phrase the preview shows.

const WS = (() => {
    const size = (n) => {
        if (n === null || n === undefined) return "—";
        const u = ["B", "KB", "MB", "GB"];
        let i = 0;
        while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
        return i ? `${n.toFixed(1)} ${u[i]}` : `${n} B`;
    };
    const age = (t) => {
        if (!t) return "—";
        const d = (Date.now() / 1000 - t) / 86400;
        return d < 1 ? `${Math.max(0, Math.round(d * 24))} h` : `${Math.round(d)} d`;
    };
    const ACTION = { archive: "Archive", restore: "Restore", delete: "Delete permanently" };

    function reasonText(r) {
        return `${r.label}: ${r.text}${r.source ? ` [${r.source}]` : ""}`;
    }

    function close(back) { back.remove(); document.removeEventListener("keydown", back._esc); }

    // Open the preview dialog of `action` for `selection` ({ids: [...]} and/or {filter: {...}}). opts.onDone(result) after a change.
    async function preview(action, selection, opts = {}) {
        const box = el("div", { class: "ws-modal", role: "dialog", "aria-modal": "true", "aria-label": `${ACTION[action]} preview` }, el("div", { class: "empty" }, "Preparing the preview…"));
        const back = el("div", { class: "ws-backdrop" }, box);
        back._esc = (ev) => { if (ev.key === "Escape") close(back); };
        document.addEventListener("keydown", back._esc);
        back.addEventListener("click", (ev) => { if (ev.target === back) close(back); });
        document.body.append(back);
        let p;
        try { p = await api(`${opts.base || "workspace"}/preview`, { action, selection }); }
        catch (e) { box.replaceChildren(el("div", { class: "msg bad" }, e.message), el("div", { class: "actions" }, el("button", { type: "button", onclick: () => close(back) }, "Close"))); return; }
        render(box, back, p, selection, opts);
    }

    function render(box, back, p, selection, opts) {
        const c = p.counts;
        const msg = el("div");
        const head = el("h2", {}, `${ACTION[p.action]}: preview`, el("span", { class: "right hint" }, p.plan_id ? `plan ${p.plan_id}` : ""));
        const stats = el("div", { class: "stats" },
            ...[["Items", c.targets], [opts.entriesLabel || "Catalogue entries", c.entries], ["Files", fmt.int(c.files)], ["Disk usage", size(c.bytes)], ["Skipped", c.skipped]]
                .map(([k, v]) => el("div", { class: "stat" }, el("div", { class: "k" }, k), el("div", { class: "v" }, String(v)))));
        const kinds = Object.entries(c.by_kind).map(([k, v]) => `${v} ${k}${v > 1 ? "s" : ""}`).join(", ");
        const statuses = Object.entries(c.by_status).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${v}`).join(" · ");
        const nodes = [head, stats,
            el("div", { class: "hint" }, `${kinds || "nothing"}${statuses ? ` — entries by status: ${statuses}` : ""}`),
            el("div", { class: "hint" }, `Destination: ${p.destination}`)];
        for (const w of p.warnings) nodes.push(el("div", { class: "msg warn" }, w));
        if (p.targets.length) nodes.push(el("details", { class: "advanced", open: p.targets.length <= 12 }, el("summary", {}, `What changes (${p.targets.length})`),
            el("div", { class: "table-wrap ws-scroll" }, el("table", { class: "data compact" },
                el("thead", {}, el("tr", {}, ["item", "status", "origin", "entries", "files", "size", "path"].map((h) => el("th", {}, h)))),
                el("tbody", {}, p.targets.slice(0, 300).map((t) => el("tr", {}, el("td", { class: "mono" }, t.label || t.id), el("td", {}, t.status || "—"), el("td", {}, t.origin || "—"),
                    el("td", { class: "num" }, t.entries ?? "—"), el("td", { class: "num" }, t.files), el("td", { class: "num" }, size(t.bytes)), el("td", { class: "mono hint" }, `runs/${t.path}`))))))));
        if (p.skipped.length) {
            const why = {};
            for (const s of p.skipped) for (const r of s.reasons.slice(0, 1)) why[r.label] = (why[r.label] || 0) + 1;
            nodes.push(el("details", { class: "advanced", open: !p.targets.length }, el("summary", {}, `Skipped and protected (${p.skipped.length}): ${Object.entries(why).map(([k, v]) => `${k} ${v}`).join(", ")}`),
                el("div", { class: "hint" }, "Protected items are never archived or deleted. The first reason is what decided; the files named in brackets are the dependencies."),
                el("div", { class: "table-wrap ws-scroll" }, el("table", { class: "data compact" },
                    el("thead", {}, el("tr", {}, ["item", "status", "why"].map((h) => el("th", {}, h)))),
                    el("tbody", {}, p.skipped.slice(0, 300).map((s) => el("tr", {}, el("td", { class: "mono" }, s.name ? `${s.name} (${s.id})` : s.id), el("td", {}, s.status || "—"),
                        el("td", { class: "hint" }, s.reasons.slice(0, 4).map((r) => el("div", {}, reasonText(r))), s.reasons.length > 4 ? el("div", {}, `… ${s.reasons.length - 4} more`) : null))))))));
        }
        if (p.files_total) nodes.push(el("details", { class: "advanced" }, el("summary", {}, `Affected files (${fmt.int(p.files_total)})`),
            el("pre", { class: "log ws-scroll" }, p.files.map((f) => `${f.path}  ${size(f.bytes)}`).join("\n") + (p.files_total > p.files.length ? `\n… ${p.files_total - p.files.length} more` : ""))));
        const actions = el("div", { class: "actions" });
        const cancel = el("button", { type: "button", onclick: () => close(back) }, p.plan_id ? "Cancel" : "Close");
        if (p.plan_id) {
            if (p.action === "archive") {
                const note = el("input", { type: "text", id: "ws-note", placeholder: "note (optional): why these were archived", spellcheck: "false" });
                const go = el("button", { class: "primary", type: "button", id: "ws-apply" }, `Archive ${c.targets} item${c.targets > 1 ? "s" : ""}`);
                go.addEventListener("click", () => apply(box, back, msg, go, `${opts.base || "workspace"}/archive`, { selection, plan_id: p.plan_id, note: note.value }, opts));
                actions.append(note, go);
            } else if (p.action === "restore") {
                const go = el("button", { class: "primary", type: "button", id: "ws-apply" }, `Restore ${c.targets} item${c.targets > 1 ? "s" : ""}`);
                go.addEventListener("click", () => apply(box, back, msg, go, `${opts.base || "workspace"}/restore`, { selection, plan_id: p.plan_id }, opts));
                actions.append(go);
            } else {
                const phrase = el("input", { type: "text", id: "ws-confirm", placeholder: `type ${p.confirm_phrase}`, spellcheck: "false", autocomplete: "off" });
                const go = el("button", { class: "danger", type: "button", id: "ws-apply", disabled: true }, `Delete ${c.targets} item${c.targets > 1 ? "s" : ""} permanently`);
                phrase.addEventListener("input", () => { go.disabled = phrase.value.trim() !== p.confirm_phrase; });
                go.addEventListener("click", () => apply(box, back, msg, go, `${opts.base || "workspace"}/delete`, { selection, plan_id: p.plan_id, confirm: phrase.value }, opts));
                actions.append(el("label", { class: "hint" }, `To confirm, type `, el("b", { class: "mono" }, p.confirm_phrase), " "), phrase, go);
            }
        } else nodes.push(el("div", { class: "msg info" }, "Nothing in this selection can be changed."));
        actions.append(cancel);
        box.replaceChildren(...nodes, actions, msg);
    }

    async function apply(box, back, msg, button, path, body, opts) {
        button.disabled = true;
        msg.replaceChildren(el("div", { class: "msg info" }, "Working…"));
        try {
            const r = await api(path, body);
            const text = r.archive_id ? `Archived ${r.items} item(s), ${size(r.bytes)}, as ${r.archive_id}. Restore them from the Archived tab of the Skill Library.`
                : r.restored ? `Restored ${r.restored.length} item(s) to their original places.`
                : `Deleted ${r.deleted} item(s), ${size(r.bytes)}${r.failed.length ? `; ${r.failed.length} failed` : ""}. Recorded in ${r.log}.`;
            box.replaceChildren(el("h2", {}, "Done"), el("div", { class: "msg ok", id: "ws-result" }, text),
                el("div", { class: "actions" }, el("button", { type: "button", onclick: () => close(back) }, "Close")));
            if (opts.onDone) opts.onDone(r);
        } catch (e) {
            button.disabled = false;
            msg.replaceChildren(el("div", { class: "msg bad" }, e.message));
        }
    }

    // The Archived view: every archive with its items, restore and permanent deletion through the same preview.
    async function archivesPanel(host, opts = {}) {
        host.replaceChildren(el("div", { class: "empty" }, "Loading…"));
        let a;
        try { a = await api("workspace/archives"); } catch (e) { host.replaceChildren(el("div", { class: "msg bad" }, e.message)); return; }
        const reload = () => { archivesPanel(host, opts); if (opts.onChange) opts.onChange(); };
        const nodes = [el("div", { class: "hint" }, `Archived items are kept under runs/_archive/workspace/ and left out of the catalogue, the Discovery page and the Skill Library's Libraries. `
            + `${a.archived_items} item(s), ${size(a.bytes)} archived. Restoring moves them back to where they were.`)];
        if (!a.archives.length) nodes.push(el("div", { class: "empty" }, "Nothing has been archived."));
        for (const x of a.archives) {
            const live = x.items.filter((i) => i.status === "archived");
            nodes.push(el("div", { class: "ws-archive", "data-archive": x.archive_id },
                el("div", { class: "t" }, el("b", { class: "mono" }, x.archive_id), " ", el("span", { class: `badge ${x.status === "archived" ? "done" : "stopped"}` }, x.status),
                    el("span", { class: "hint" }, ` ${x.created} · ${x.items.length} item(s) · ${x.tool}${x.note ? " · " + x.note : ""}`),
                    el("span", { class: "right" }, live.length ? el("button", { class: "small", type: "button", onclick: () => preview("restore", { ids: [x.id] }, { onDone: reload }) }, `Restore all (${live.length})`) : null,
                        live.length ? el("button", { class: "small danger", type: "button", onclick: () => preview("delete", { ids: [x.id] }, { onDone: reload }) }, "Delete permanently…") : null)),
                el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, ["#", "item", "kind", "status at archive", "entries", "size", "original path", "now", ""].map((h) => el("th", {}, h)))),
                    el("tbody", {}, x.items.map((it) => el("tr", {}, el("td", { class: "num" }, it.n), el("td", {}, it.label), el("td", {}, it.kind), el("td", {}, it.summary?.status || "—"),
                        el("td", { class: "num" }, (it.entries || []).length), el("td", { class: "num" }, size(it.bytes)), el("td", { class: "mono hint" }, `runs/${it.original}`),
                        el("td", {}, el("span", { class: `badge ${it.status === "archived" ? "done" : "stopped"}` }, it.status), it.status === "archived" && !it.present ? el("span", { class: "badge failed" }, "files missing") : null),
                        el("td", {}, it.status === "archived" ? el("div", { class: "actions" },
                            el("button", { class: "small", type: "button", onclick: () => preview("restore", { ids: [it.id] }, { onDone: reload }) }, "Restore"),
                            el("button", { class: "small danger", type: "button", onclick: () => preview("delete", { ids: [it.id] }, { onDone: reload }) }, "Delete…")) : null))))),
                x.items.some((it) => (it.entries || []).length) ? el("details", { class: "advanced" }, el("summary", {}, "Catalogue entries in this archive"),
                    el("div", { class: "table-wrap ws-scroll" }, el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, ["entry", "status", "origin", "run", "sha256"].map((h) => el("th", {}, h)))),
                        el("tbody", {}, x.items.flatMap((it) => (it.entries || []).map((e) => el("tr", {}, el("td", {}, e.name || e.id), el("td", {}, e.status || "—"), el("td", {}, e.origin || "—"),
                            el("td", { class: "mono" }, e.run_id || "—"), el("td", { class: "mono" }, (e.sha256 || "").slice(0, 12) || "—")))))))) : null));
        }
        if (a.other.length) nodes.push(el("div", { class: "hint" }, "Other folders under runs/_archive (not made here, never changed): " + a.other.map((o) => `${o.path} (${size(o.bytes)})`).join(", ")));
        if (a.deletions.length) nodes.push(el("details", { class: "advanced" }, el("summary", {}, `Permanent deletions recorded (${a.deletions_total})`),
            el("pre", { class: "log ws-scroll" }, a.deletions.map((d) => `${d.time} ${d.tool} plan ${d.plan_id}: ` + d.items.map((i) => `${i.result} ${i.path} (${size(i.bytes)})`).join("; ")).join("\n"))));
        host.replaceChildren(...nodes);
    }

    // Finished entries of each queue with a Clear button per queue (the saved results, run folders and logs stay).
    const QUEUE_LABEL = { train: "training", discovery: "discovery", evaluate: "evaluation", replay: "replay", heatmap: "heatmap", games: "run replays" };
    const QUEUE_KEY = { train: "train_jobs", discovery: "discovery_jobs", evaluate: "eval_jobs", replay: "replay_jobs", heatmap: "heatmap_jobs", games: "games_jobs" };
    function finishedQueues(host, st, onCleared) {
        const done = Object.entries(QUEUE_KEY).map(([q, k]) => [q, (st[k] || []).filter((j) => ["done", "failed", "stopped"].includes(j.status)).length]).filter(([, n]) => n);
        if (!done.length) { host.replaceChildren(el("span", { class: "hint" }, "No finished jobs in the queues.")); return; }
        host.replaceChildren(el("span", { class: "hint" }, "Finished queue entries (results are kept): "), ...done.map(([q, n]) =>
            el("button", { class: "small", type: "button", "data-queue": q, title: `forget the finished ${QUEUE_LABEL[q]} jobs; their results, run folders and logs stay`,
                onclick: async () => { try { const r = await api("clear", { queues: [q] }); toast(`Cleared ${r.removed} finished ${QUEUE_LABEL[q]} job(s)`); } catch (e) { toast(e.message); } if (onCleared) onCleared(); } },
                `Clear ${QUEUE_LABEL[q]} (${n})`)));
    }

    // The active workspace view: hidden history (nothing moves) and an optional focused library.
    async function setView(body) { return api("workspace/view", body); }
    const hide = (ids, note) => setView({ hide: ids, note: note || "" });
    const unhide = (ids) => setView({ unhide: ids });
    const focus = (library) => setView({ focus: library || null });

    // A banner for pages that honour the focus. state = {showAll}; opts.onChange() after a change, opts.what = "entries" | "runs" | "libraries".
    function focusBanner(host, view, state, opts = {}) {
        if (!host) return;
        if (!view || !view.focus) { host.replaceChildren(); return; }
        const toggle = el("button", { class: "small", type: "button", id: "ws-focus-toggle", onclick: () => { state.showAll = !state.showAll; if (opts.onToggle) opts.onToggle(); focusBanner(host, view, state, opts); } },
            state.showAll ? "Show the focused library only" : "Show everything");
        const clear = el("button", { class: "small", type: "button", id: "ws-focus-clear", onclick: async () => { try { await focus(null); toast("Focus cleared"); } catch (e) { toast(e.message); } if (opts.onChange) opts.onChange(); } }, "Clear focus");
        host.replaceChildren(el("div", { class: "msg info ws-focus" }, `Workspace focused on ${view.focus_path || "runs/" + view.focus}: `,
            state.showAll ? `showing all ${opts.what || "items"} (focus kept).` : `only its ${opts.what || "items"} are shown.`, " ", toggle, " ", clear));
    }

    // A form that creates a new, empty capability library under runs/. opts.onCreated(result); opts.focus: default for "focus the workspace on it"; opts.noFocus: no such choice.
    function freshLibraryForm(host, opts = {}) {
        const name = el("input", { type: "text", class: "ws-libname", placeholder: "new library name, e.g. disc_2027_a", spellcheck: "false", autocomplete: "off" });
        // opts.noFocus: the page does not use the workspace focus (Capabilities), so there is no choice and the new library is not focused
        const foc = opts.noFocus ? null : el("input", { type: "checkbox", class: "ws-fresh-focus switch", role: "switch", checked: opts.focus !== false });
        const go = el("button", { type: "button", class: "small ws-fresh" }, "Create empty library");
        const msg = el("div");
        go.addEventListener("click", async () => {
            msg.replaceChildren();
            try {
                const r = await api("workspace/fresh-library", { name: name.value.trim(), focus: !!foc?.checked });
                msg.replaceChildren(el("div", { class: "msg ok" }, `Created ${r.library} (${r.library_id})${r.focused ? "; the workspace now shows this library only (Clear focus to see everything)" : ""}. Next: ${r.next}`));
                if (opts.onCreated) opts.onCreated(r);
            } catch (e) { msg.replaceChildren(el("div", { class: "msg bad" }, e.message)); }
        });
        host.replaceChildren(el("div", { class: "hint" }, opts.hint || "A fresh library starts with no capabilities and no discovery history; existing libraries and their evidence stay as they are."),
            el("div", { class: "actions" }, name, foc ? el("label", { class: "inline hint" }, foc, " focus the workspace on it") : null, go), msg);
    }

    return { preview, archivesPanel, freshLibraryForm, finishedQueues, size, age, reasonText, hide, unhide, focus, focusBanner };
})();
