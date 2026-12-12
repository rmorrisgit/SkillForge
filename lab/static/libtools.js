// SkillForge Lab, Capabilities › Library management › Library tools: the discovery CLI's manifest snapshot
// (`skillforge.discovery library snapshot`) and human-reference predictive capabilities (`skillforge.discovery predictive-references`).
// Moved here from the Discovery page unchanged: the server plans the command (/api/discovery/tool-plan) and queues the job (/api/discovery/tool,
// the discovery queue); nothing here decides what is written.
(function () {
    let LIBS = [];              // /api/discovery/libraries
    const TOOL_LABEL = { references: "reference library", manifest: "manifest" };
    const val = (id) => $(id).value;

    function options(sel, items, keep) {
        const cur = keep ?? sel.value;
        sel.replaceChildren(...items.map(([v, label]) => el("option", { value: v }, label)));
        if (items.some(([v]) => v === cur)) sel.value = cur;
    }

    function toolSpec(p) {
        if (p === "mf") return { tool: "manifest", library: val("mf-library"), origin: val("mf-origin") };
        return { tool: "references", library: val("rf-library") };
    }

    const timers = {};
    function planTool(p) {
        clearTimeout(timers[p]);
        timers[p] = setTimeout(async () => {
            $(`${p}-msg`).replaceChildren();
            if (p === "mf" && !val("mf-library")) {            // nothing to plan yet (a fresh workspace): say what is missing, do not ask the server
                $("mf-command").querySelector("span").textContent = "";
                $("mf-msg").append(el("div", { class: "hint" }, "No capability library yet: discovery registers accepted skills into one, then a manifest can be frozen from it."));
                $("mf-queue").disabled = true;
                return;
            }
            try {
                const plan = await api("discovery/tool-plan", toolSpec(p));
                $(`${p}-command`).querySelector("span").textContent = plan.command;
                $(`${p}-queue`).disabled = false;
            } catch (e) {
                $(`${p}-command`).querySelector("span").textContent = "";
                $(`${p}-msg`).append(el("div", { class: "msg bad" }, e.message));
                $(`${p}-queue`).disabled = true;
            }
        }, 200);
    }

    async function queueTool(p) {
        try { const j = await api("discovery/tool", toolSpec(p)); toast(`Queued ${TOOL_LABEL[j.kind] || j.kind} job ${j.name} (Discovery queue)`); }
        catch (e) { toast(e.message); }
    }

    async function loadLibraries() {
        try { LIBS = (await api("discovery/libraries")).libraries; } catch { LIBS = []; }
        options($("mf-library"), LIBS.length ? LIBS.map((l) => [l.library, `${l.library} · ${l.capability_kind} · ${l.origins.join(", ") || "empty"}`])
            : [["", "no capability libraries under runs/"]]);
        fillOrigins();
        planTool("mf");
        planTool("rf");
    }

    function fillOrigins() {
        const l = LIBS.find((x) => x.library === val("mf-library"));
        const pred = l?.capability_kind === "predictive";
        $("mf-origin-wrap").hidden = !pred;
        options($("mf-origin"), pred ? l.origins.map((o) => [o, o]) : []);
    }

    function start() {
        if (!$("lib-tools")) return;
        $("mf-library").addEventListener("input", () => { fillOrigins(); planTool("mf"); });
        $("mf-origin").addEventListener("input", () => planTool("mf"));
        $("rf-library").addEventListener("input", () => planTool("rf"));
        for (const p of ["mf", "rf"]) {
            $(`${p}-copy`).addEventListener("click", () => copyText($(`${p}-command`).querySelector("span").textContent));
            $(`${p}-queue`).addEventListener("click", () => queueTool(p));
        }
        $("refresh")?.addEventListener("click", loadLibraries);          // the page's Refresh also re-reads the libraries listed here
        loadLibraries();
    }

    start();
})();
