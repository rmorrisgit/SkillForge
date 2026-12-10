// Example experiments panel on the Experiments page. The rows come from /api/library/examples, the same catalogue the Library
// page reads (bundled replays + their stored configurations), so the two never disagree. Load settings uses lab.js's
// loadSettingsFromLibrary (the Library's settings API, the loaded-settings banner); it fills the form and never queues anything.

const EX_KEY = "skillforge.examples.collapsed";

function exCheckpoint(ex) {
    return ex.checkpoint === "final" ? "final model" : fmt.int(ex.recorded_timesteps);
}

function exLevel(o) {
    if (!o.levels_cleared) return "level not cleared";
    const t = o.level_clear_ticks?.[0];
    return `level cleared${t ? ` in ${fmt.int(t)} ticks` : ""}`;
}

function exDifferences(ex) {
    if (!ex.notable.length) return "defaults";
    return ex.notable.map((n) => `${n.key.split(".").pop()} ${fmt.value(n.value)} (default ${fmt.value(n.default)})`).join(", ");
}

function exRow(ex) {
    let budget = "original";
    const hasChoice = ex.budgets.length > 1;
    const select = hasChoice ? el("select", { class: "ex-budget", title: "Which training budget to load. Only the original budget reproduces the experiment's settings.", "aria-label": `Training budget for ${ex.name}` },
        ex.budgets.map((b) => el("option", { value: b.key }, b.key === "original" ? `${fmt.steps(b.timesteps)} original` : `${fmt.steps(b.timesteps)} checkpoint (new experiment)`))) : null;
    if (select) select.addEventListener("change", () => { budget = select.value; });
    const status = ex.config_status;
    const o = ex.replay.outcome;
    const loadBtn = el("button", { class: "small primary", type: "button", disabled: !ex.can_load,
        title: ex.can_load ? "Fill the training form with this experiment's settings. Nothing is queued." : "No configuration available" },
        "Load settings");
    loadBtn.addEventListener("click", () => loadSettingsFromLibrary(ex.id, ex.replay_file, budget));
    return el("div", { class: "ex-row", "data-example": ex.replay_file },
        el("div", { class: "ex-main" },
            el("div", { class: "ex-title" },
                el("b", {}, ex.name),
                el("span", { class: `badge ${status.level === "ok" ? "done" : status.level === "bad" ? "failed" : "stopped"}`, title: `${status.label}. ${status.covers ? "The training hash covers " + status.covers : ""}` },
                    status.verification === "match" ? "hashes verified" : status.verification === "mismatch" ? "hash mismatch" : "unverified")),
            el("div", { class: "hint ex-meta" },
                `${ex.objective} · seed ${ex.seed} · budget `, select || fmt.steps(ex.training_budget),
                ` · checkpoint ${exCheckpoint(ex)} · differs: ${exDifferences(ex)}`),
            el("div", { class: "hint ex-meta" },
                `replay score ${fmt.int(o.score)} · ${exLevel(o)} · one selected episode, not an average`)),
        el("div", { class: "actions ex-actions" },
            loadBtn,
            el("a", { class: "btn", href: ex.watch_url, target: "_blank", rel: "noopener", title: "Open this replay on the Replay page" }, "Watch replay"),
            el("a", { class: "btn", href: ex.details_url, title: "Open this experiment in the Library" }, "View details")));
}

async function loadExamples() {
    const body = $("examples-body");
    let data;
    try { data = await api("library/examples"); }
    catch (e) { body.replaceChildren(el("div", { class: "msg bad" }, `Could not load the example experiments: ${e.message}`)); return; }
    $("examples-count").textContent = data.examples.length ? `${data.examples.length} bundled` : "";
    if (!data.examples.length) {
        body.replaceChildren(el("div", { class: "empty" }, "No bundled examples found (pacman_gym/web/replays/index.json lists no replays). ",
            el("a", { href: "/library.html" }, "Open the Library")));
        return;
    }
    body.replaceChildren(
        el("div", { class: "hint ex-note" }, "Bundled replays and their training settings. Loading settings fills the form; it never starts or queues training, and it trains a new model from scratch."),
        ...data.examples.map(exRow));
}

function setExamplesCollapsed(collapsed) {
    $("examples-body").hidden = collapsed;
    $("examples-toggle").textContent = collapsed ? "Show" : "Hide";
    $("examples-toggle").setAttribute("aria-expanded", String(!collapsed));
    try { localStorage.setItem(EX_KEY, collapsed ? "1" : "0"); } catch { /* storage unavailable */ }
}

$("examples-toggle").addEventListener("click", () => setExamplesCollapsed(!$("examples-body").hidden));
setExamplesCollapsed((() => { try { return localStorage.getItem(EX_KEY) === "1"; } catch { return false; } })());
loadExamples();
