// SkillForge Lab, Evaluation: two analyses queued as Lab jobs (capabilities/evaluate), their queue and their results. Moved here from the Capabilities page unchanged.
//   Capability evaluation              one capability version (EVAL_PICK) against a trained Standard PPO policy: its usefulness relative to that reference policy
//   Hybrid PPO selection analysis      a trained Hybrid PPO policy's own capability set: how the policy selects its existing capabilities; no capability is chosen
// The two workflows share only the games / decisions / seed settings; the capability picked for the first never reaches the second.
// Links: ?library=<library>&ref=<skill_id>@vN preselects a capability; ?run=<policy run> a policy; ?job=<id> opens a queued or finished evaluation.
// Untrusted text is only inserted with el() / textContent.
"use strict";

const { plural, short, fmtNum, libName, libTitle, originBadge, eligBadge, entryUrl, setUrl, setKindBadge, msg: capMsg } = CAP;
let OVERVIEW = null, OPTIONS = null, CAPSETS = [], MODEL_RUNS = [], evalFilter = null;
let EVAL_PICK = null;                                         // {library, skill_id, version, ...version record}
let modelPlanTimer = null;
const msg = (id, text, bad) => capMsg($(id), text, bad);
const libOf = (library) => OVERVIEW?.libraries.find((l) => l.library === library);
const qsp = new URLSearchParams(location.search);

// ---- Model suite evaluation (default and extended episode step limits) ------------------------------------------------------------------------------------

function selectedModelRun() {
    return MODEL_RUNS.find((r) => r.name === $("m-run").value) || null;
}

function modelDefaultSteps(r) {
    return Number.isInteger(r?.max_episode_steps) && r.max_episode_steps > 0 ? r.max_episode_steps : 10000;
}

function modelSuiteDetails(r) {
    if (Array.isArray(r?.suite_details) && r.suite_details.length) return r.suite_details;
    return (r?.suites || []).map((name) => ({ name, episodes: null, deterministic: null, noop_max: null }));
}

function suiteDisplayLabel(s) {
    let base = s.name;
    if (typeof s.deterministic === "boolean" && typeof s.noop_max === "number") {
        const mode = s.deterministic ? "Deterministic" : "Stochastic";
        const start = s.noop_max === 0 ? "Fixed start" : "Random start delay";
        base = `${mode} — ${start}`;
    }
    const count = Number.isInteger(s.episodes) ? ` (${s.episodes} ${s.episodes === 1 ? "game" : "games"})` : "";
    return `${base}${count}`;
}

function selectedSuiteNames() {
    const boxes = [...document.querySelectorAll('#m-suites input[data-suite]')];
    return boxes.filter((cb) => cb.checked).map((cb) => cb.dataset.suite);
}

function syncAllSuitesBox() {
    const allCb = $("m-suite-all");
    const boxes = [...document.querySelectorAll('#m-suites input[data-suite]')];
    if (!allCb || !boxes.length) return;
    const checked = boxes.filter((cb) => cb.checked).length;
    allCb.checked = checked === boxes.length;
    allCb.indeterminate = checked > 0 && checked < boxes.length;
    const r = selectedModelRun();
    const details = modelSuiteDetails(r);
    const picked = new Set(selectedSuiteNames());
    const games = details.filter((s) => picked.has(s.name)).reduce((acc, s) => acc + (Number.isInteger(s.episodes) ? s.episodes : 0), 0);
    const hasCounts = details.some((s) => Number.isInteger(s.episodes));
    $("m-suite-hint").textContent = checked === 0
        ? "· none selected"
        : `· ${checked === boxes.length ? "all" : `${checked}/${boxes.length}`} selected${hasCounts ? ` (${games} ${games === 1 ? "game" : "games"})` : ""}`;
}

function fillModelSuites(r) {
    const box = $("m-suites");
    const details = modelSuiteDetails(r);
    if (!r || !details.length) {
        box.replaceChildren(el("span", { class: "hint" }, "No evaluation suites configured for this model."));
        $("m-suite-hint").textContent = "";
        return;
    }
    const totalGames = details.reduce((acc, s) => acc + (Number.isInteger(s.episodes) ? s.episodes : 0), 0);
    const hasCounts = details.some((s) => Number.isInteger(s.episodes));
    const allCb = el("input", { type: "checkbox", id: "m-suite-all", checked: true });
    allCb.addEventListener("change", () => {
        const want = allCb.checked;
        document.querySelectorAll('#m-suites input[data-suite]').forEach((cb) => { cb.checked = want; });
        syncAllSuitesBox();
        refreshModelPlan();
    });
    const items = [
        el("label", { title: "Evaluate all configured suites for this model" }, allCb, el("b", {}, `All suites${hasCounts ? ` (${totalGames} ${totalGames === 1 ? "game" : "games"})` : ""}`)),
        ...details.map((s) => {
            const cb = el("input", { type: "checkbox", "data-suite": s.name, checked: true });
            cb.addEventListener("change", () => { syncAllSuitesBox(); refreshModelPlan(); });
            const tip = `${s.name}${s.noop_max != null ? ` · noop_max=${s.noop_max}` : ""}${s.deterministic != null ? ` · ${s.deterministic ? "argmax" : "sampled"}` : ""}`;
            return el("label", { title: tip }, cb, suiteDisplayLabel(s));
        }),
    ];
    box.replaceChildren(...items);
    syncAllSuitesBox();
}

function updatePresetButtons() {
    const r = selectedModelRun();
    const def = modelDefaultSteps(r);
    const val = Number($("m-steps").value);
    const defBtn = $("m-preset-default");
    if (defBtn) defBtn.textContent = `Model default (${fmt.int(def)})`;
    document.querySelectorAll("[data-step-preset]").forEach((btn) => {
        const p = btn.dataset.stepPreset;
        const active = p === "default" ? (!val || val === def) : val === Number(p);
        btn.classList.toggle("primary", active);
    });
}

function modelEvalBody() {
    const r = selectedModelRun();
    const raw = $("m-steps").value.trim();
    const steps = raw ? Number(raw) : null;
    const boxes = [...document.querySelectorAll('#m-suites input[data-suite]')];
    const picked = selectedSuiteNames();
    const suites = boxes.length && picked.length < boxes.length ? picked : null;
    return {
        run: r ? r.name : "",
        checkpoint: $("m-ck").value || "final",
        suites,
        max_episode_steps: steps,
        progress: true,
        record_replay: $("m-replay").checked,
        replay_select: $("m-replay-sel").value || "auto",
    };
}

function refreshModelPlan() {
    clearTimeout(modelPlanTimer);
    updatePresetButtons();
    const r = selectedModelRun();
    if (!r) {
        $("m-queue").disabled = true;
        $("m-why").textContent = "No local trained model with weights or checkpoints.";
        $("m-limit-hint").replaceChildren();
        $("m-cmd").textContent = "";
        return;
    }
    const boxes = [...document.querySelectorAll('#m-suites input[data-suite]')];
    const picked = selectedSuiteNames();
    if (boxes.length && !picked.length) {
        $("m-queue").disabled = true;
        $("m-why").textContent = "Select at least one evaluation suite.";
        $("m-cmd").textContent = "";
        return;
    }
    modelPlanTimer = setTimeout(async () => {
        try {
            const p = await api("evaluate-plan", modelEvalBody());
            $("m-queue").disabled = false;
            $("m-why").textContent = "";
            const hint = $("m-limit-hint");
            const parts = [];
            if (p.extended_evaluation) {
                parts.push(el("span", { class: "badge running", style: "margin-right:6px" }, `Extended · ${fmt.int(p.max_episode_steps)} steps`));
            } else {
                parts.push(el("span", { class: "tag", style: "margin-right:6px" }, `Default · ${fmt.int(p.max_episode_steps)} steps`));
            }
            if (p.partial_evaluation) {
                parts.push(el("span", { class: "badge diag", style: "margin-right:6px" }, `Partial · ${p.suites.length}/${p.configured_suites.length} suites (${p.total_episodes} ${p.total_episodes === 1 ? "game" : "games"})`));
            } else if (p.total_episodes) {
                parts.push(el("span", { class: "tag", style: "margin-right:6px" }, `All suites (${p.total_episodes} ${p.total_episodes === 1 ? "game" : "games"})`));
            }
            parts.push("eval_hash ", el("span", { class: "mono" }, short(p.eval_hash)));
            hint.replaceChildren(...parts);
            $("m-cmd").textContent = p.command;
        } catch (e) {
            $("m-queue").disabled = true;
            $("m-why").textContent = e.message;
            $("m-cmd").textContent = "";
        }
    }, 120);
}

function fillModelRuns() {
    const want = qsp.get("run");
    const keep = $("m-run").value;
    const usable = MODEL_RUNS.filter((r) => !r.read_only && (r.has_model || (r.checkpoints && r.checkpoints.length)));
    $("m-run").replaceChildren(...(usable.length
        ? usable.map((r) => el("option", { value: r.name },
            `${r.display_name || r.name} (${r.classification?.label || r.objective || "?"}, default ${fmt.int(modelDefaultSteps(r))} steps)`))
        : [el("option", { value: "" }, "no local trained models with weights found")]));
    if (want && usable.some((r) => r.name === want)) $("m-run").value = want;
    else if (keep && usable.some((r) => r.name === keep)) $("m-run").value = keep;
    const fillModelCk = () => {
        const r = selectedModelRun();
        $("m-ck").replaceChildren(...ckOptions(r));
        if (r) {
            const def = modelDefaultSteps(r);
            $("m-steps").placeholder = String(def);
            if (!$("m-steps").value) $("m-steps").value = String(def);
        }
        fillModelSuites(r);
        refreshModelPlan();
    };
    $("m-run").onchange = () => {
        const r = selectedModelRun();
        if (r) $("m-steps").value = String(modelDefaultSteps(r));
        fillModelCk();
    };
    $("m-ck").onchange = refreshModelPlan;
    fillModelCk();
}

function renderModelEvaluations() {
    const rows = [];
    for (const r of MODEL_RUNS) {
        for (const ev of (r.standalone_evaluations || [])) {
            rows.push({ run: r, ev });
        }
    }
    rows.sort((a, b) => String(b.ev.created || b.ev.file).localeCompare(String(a.ev.created || a.ev.file)));
    $("mev-count").textContent = rows.length ? `${rows.length} saved` : "";
    if (!rows.length) {
        $("model-evals").replaceChildren(el("div", { class: "empty" }, "No standalone model evaluations saved yet. Queue a model suite evaluation above; results are saved in the model's run folder without overwriting history."));
        return;
    }
    const fmtEnding = (sm) => {
        const eps = sm?.episodes;
        if (!eps) return "—";
        const trunc = sm.truncated_episodes ?? Math.round((sm.truncated_rate || 0) * eps);
        const nat = sm.natural_end_episodes ?? (eps - trunc);
        return `${nat} natural / ${trunc} truncated`;
    };
    $("model-evals").replaceChildren(el("div", { class: "table-wrap" }, el("table", { class: "data compact" },
        el("thead", {}, el("tr", {}, ...["model · checkpoint", "episode limit", "eval_hash", "suite", "score", "levels", "steps (mean / max)", "episode endings", "recorded"].map((h, i) => el("th", { class: i >= 4 && i <= 6 ? "num" : "" }, h)))),
        el("tbody", {}, ...rows.flatMap(({ run, ev }) => {
            const entries = Object.entries(ev.suites || {});
            const effSteps = ev.max_episode_steps ?? ev.eval_protocol?.max_episode_steps;
            const cfgSteps = ev.configured_max_episode_steps ?? run.max_episode_steps;
            const ext = !!ev.extended_evaluation || (effSteps != null && cfgSteps != null && Number(effSteps) !== Number(cfgSteps));
            const limitCell = el("td", {},
                el("span", { class: ext ? "badge running" : "tag" }, ext ? `Extended · ${fmt.int(effSteps)}` : `Default · ${effSteps != null ? fmt.int(effSteps) : "?"}`),
                ev.partial_evaluation ? el("span", { class: "badge diag", style: "margin-left:4px" }, `Partial · ${(ev.selected_suites || entries.map(([n]) => n)).length}/${(ev.configured_suites || []).length || "?"}`) : null,
                ext && cfgSteps != null ? el("div", { class: "hint" }, `model default ${fmt.int(cfgSteps)}`) : null);
            return (entries.length ? entries : [["—", {}]]).map(([sname, sm], idx) => el("tr", {},
                el("td", {}, idx === 0 ? [el("a", { href: `/library.html?id=${encodeURIComponent(`local:${run.name}`)}` }, run.display_name || run.name), el("span", { class: "hint" }, ` · ${ckLabel(ev.label)}`)] : ""),
                idx === 0 ? limitCell : el("td", {}),
                el("td", { class: "mono hint", title: ev.eval_hash || "" }, idx === 0 ? (ev.eval_hash ? short(ev.eval_hash) : "—") : ""),
                el("td", {}, sname),
                el("td", { class: "num" }, sm.score?.mean != null ? `${fmt.int(sm.score.mean)} ± ${fmt.int(sm.score.std ?? 0)}` : "—"),
                el("td", { class: "num" }, sm.levels_cleared?.mean != null ? fmt.num(sm.levels_cleared.mean, 2) : "—"),
                el("td", { class: "num" }, sm.steps?.mean != null ? `${fmt.int(sm.steps.mean)} / ${fmt.int(sm.steps.max ?? sm.steps.mean)}` : "—"),
                el("td", {}, fmtEnding(sm)),
                el("td", { class: "hint" }, idx === 0 ? (ev.created || "—") : "")));
        })))));
}

// ---- Capability evaluation: the compact single-capability picker ------------------------------------------------------------------------------------------

function fillEvalLibraries() {
    const keep = EVAL_PICK?.library || $("e-lib").value;
    const libs = OVERVIEW.libraries.filter((l) => l.skills.some((s) => s.versions.length));
    $("e-lib").replaceChildren(el("option", { value: "" }, libs.length ? "Choose a library…" : "no capability library"),
        ...libs.map((l) => el("option", { value: l.library, title: libTitle(l) }, `${libName(l)} · ${l.kind}`)));
    if (libs.some((l) => l.library === keep)) $("e-lib").value = keep;
    fillEvalVersions();
}

function fillEvalVersions(want) {
    const lib = libOf($("e-lib").value);
    const keep = want || (EVAL_PICK && EVAL_PICK.library === lib?.library ? `${EVAL_PICK.skill_id}@v${EVAL_PICK.version}` : "");
    const opts = lib ? lib.skills.flatMap((s) => s.versions.map((v) => el("option", { value: `${s.skill_id}@v${v.version}`, disabled: !v.usable },
        `${v.name || s.name || s.skill_id} · ${s.skill_id}@v${v.version}${v.usable ? "" : " (not validated)"}`))) : [];
    $("e-ver").replaceChildren(el("option", { value: "" }, lib ? "Choose a capability version…" : "choose a library first"), ...opts);
    $("e-ver").disabled = !lib;
    if (keep && opts.some((o) => o.value === keep)) $("e-ver").value = keep;
    readEvalPick();
}

function readEvalPick() {
    const lib = libOf($("e-lib").value), ref = $("e-ver").value;
    const m = /^(.+)@v(\d+)$/.exec(ref || "");
    const skill = m && lib ? lib.skills.find((s) => s.skill_id === m[1]) : null;
    const v = skill ? skill.versions.find((x) => String(x.version) === m[2]) : null;
    EVAL_PICK = v && v.usable ? { library: lib.library, skill_id: skill.skill_id, version: v.version, name: v.name || skill.name || skill.skill_id, ...v } : null;
    $("e-ref").value = EVAL_PICK ? `${lib.library} ${ref}` : "";
    $("e-ref").dataset.library = EVAL_PICK ? lib.library : "";
    $("e-ref").dataset.ref = EVAL_PICK ? ref : "";
    const box = $("e-cap");
    box.classList.toggle("empty", !EVAL_PICK);
    if (v && !v.usable) box.replaceChildren("This version is imported and not validated on this machine, so it cannot be evaluated yet (Skill Library › library › Management › Validate imported versions).");
    else if (!EVAL_PICK) box.replaceChildren("No capability chosen.");
    else box.replaceChildren(el("b", {}, EVAL_PICK.name), el("span", { class: "mono" }, ref), originBadge(v.origin), eligBadge(v, lib.kind),
        el("a", { href: entryUrl(lib.library, skill.skill_id, v.version), title: "source, evaluation evidence and history" }, "Skill Library entry"),
        el("a", { href: "#", title: "Show only this version's results in Evaluation results", onclick: (ev) => { ev.preventDefault(); evalFilter = v.sha256; loadEvaluations().then(() => $("ev-panel").scrollIntoView({ behavior: "smooth", block: "start" })); } }, "Show its results"));
    updateEvalButton();
}

function updateEvalButton() {
    const policy = !!$("e-run").value;
    $("e-queue").disabled = !EVAL_PICK || !policy;
    $("e-why").textContent = !EVAL_PICK ? "Choose a capability version." : !policy ? "No Standard PPO policy with a model." : "";
}

const ckOptions = (r) => [...(r && r.has_model ? [el("option", { value: "final" }, "final model")] : []), ...((r && r.checkpoints) || []).map((c) => el("option", { value: c }, `${c} steps`))];

// the capability set a Hybrid PPO policy was trained with: its name and versions, linked to the Skill Library's inspector
function showHybridSet(r) {
    const box = $("h-set");
    box.hidden = !r;
    if (!r) { box.replaceChildren(); return; }
    const path = String(r.manifest || "");
    const set = CAPSETS.find((s) => (s.manifest_hash && path.includes(s.manifest_hash)) || (s.id && path.endsWith(String(s.id).split(":").slice(2).join(":"))));
    if (!set) { box.replaceChildren(el("div", {}, el("b", {}, "Capability set used by this policy")), el("div", { class: "mono" }, path || "not recorded"),
        el("div", { class: "hint" }, "This set was not found among the Skill Library's capability sets.")); return; }
    box.replaceChildren(el("div", {}, el("b", {}, "Capability set used by this policy: "), el("a", { href: setUrl(set.id), title: "Open this capability set in the Skill Library" }, set.name), " ", setKindBadge(set.production)),
        el("div", { class: "mono", title: set.versions.join("\n") }, `${plural(set.skill_count, "capability", "capabilities")}: ${set.versions.join(", ")}`),
        el("div", { class: "hint" }, `${set.action_space_size ?? "?"} policy actions · ${short(set.manifest_hash)}`));
}

function fillOptions() {
    const want = qsp.get("run");                                         // "Evaluate capabilities" from Training, Overview or Runs
    $("e-run").replaceChildren(...OPTIONS.policy_runs.map((r) => el("option", { value: r.run }, `${r.run} (${r.objective || "?"}${r.source === "reference" ? ", reference" : ""})`)));
    if (OPTIONS.policy_runs.some((r) => r.run === want)) $("e-run").value = want;
    const fillCk = () => {
        const r = OPTIONS.policy_runs.find((x) => x.run === $("e-run").value);
        $("e-ck").replaceChildren(...ckOptions(r));
        $("e-policy").textContent = r ? `${r.objective || "?"} reward, ${plural(r.checkpoints.length, "checkpoint")}. Only Standard (five-action) masked runs are offered.` : "No Standard masked PPO run with a model.";
        updateEvalButton();
    };
    $("e-run").onchange = fillCk;
    fillCk();
    const hy = OPTIONS.hybrid_runs || [];
    $("h-run").replaceChildren(...(hy.length ? hy.map((r) => el("option", { value: r.run }, `${r.run} (${r.objective || "?"}${r.source === "reference" ? ", reference" : ""}${r.options.length ? ", " + r.options.join(", ") : ""})`))
        : [el("option", { value: "" }, "no trained Hybrid PPO runs found")]));
    if (hy.some((r) => r.run === want)) $("h-run").value = want;
    const fillHck = () => {
        const r = hy.find((x) => x.run === $("h-run").value);
        $("h-ck").replaceChildren(...ckOptions(r));
        $("h-policy").textContent = r ? (r.options.includes("availability_only") ? "Primitive-only control: no selection probabilities exist." : "") : "";
        $("h-queue").disabled = !r;
        showHybridSet(r);
    };
    $("h-run").onchange = fillHck;
    fillHck();
    if (want && hy.some((r) => r.run === want)) $("h-run").scrollIntoView({ block: "nearest" });
}

// ---- results --------------------------------------------------------------------------------------------------------------------------------------------

async function loadEvaluations() {
    const d = await api(`capabilities/evaluations${evalFilter ? "?sha256=" + encodeURIComponent(evalFilter) : ""}`);
    $("ev-caveat").textContent = d.caveat;
    $("ev-count").textContent = `${d.evaluations.length}${evalFilter ? " for " + short(evalFilter) : ""}`;
    $("ev-all").hidden = !evalFilter;
    if (!d.evaluations.length) {
        $("evals").replaceChildren(el("div", { class: "empty" }, evalFilter
            ? "No saved evaluation of this capability version yet. Use Show all to see every result, or queue one above."
            : "No evaluation results yet. Choose a capability version in Capability evaluation and queue an evaluation against a Standard PPO policy, or queue a selection analysis of a trained Hybrid PPO run. Finished evaluations are listed here."));
        return;
    }
    // newest first: the Lab's own result folders start with a timestamp
    const folderOf = (r) => r.file.split("/").slice(-2)[0];
    const rows = [...d.evaluations].sort((a, b) => (folderOf(b) > folderOf(a) ? 1 : folderOf(b) < folderOf(a) ? -1 : 0));
    $("evals").replaceChildren(el("div", { class: "table-wrap" }, el("table", { class: "data compact" },
        el("thead", {}, el("tr", {}, ...["analysis", "capability", "policy · checkpoint", "settings", "available", "different", "n", "mean advantage (95% CI)", "better / worse", "always / perfect timing", "AUC", "file"].map((h) => el("th", {}, h)))),
        el("tbody", {}, ...rows.map((r) => el("tr", { "data-folder": folderOf(r), class: focusFolder && focusFolder === folderOf(r) ? "sel" : "" },
            el("td", {}, el("span", { class: "badge" }, analysisOfResult(r))),
            el("td", { class: "mono", title: r.sha256 || "" }, r.request && r.request.skill_id ? `${r.request.skill_id}@v${r.request.version}` : r.capability),
            el("td", {}, `${r.policy_run} · ${ckLabel(r.checkpoint)}`),
            el("td", { class: "hint" }, `${r.games ?? "?"} games · ${r.different_states ?? "?"} decisions · seed ${r.seed ?? "?"}`),
            el("td", {}, fmtNum(r.available_share, 3)), el("td", {}, fmtNum(r.different_share, 3)), el("td", {}, r.simulated ?? "—"),
            el("td", {}, `${fmtNum(r.advantage_mean)} (${fmtNum(r.advantage_ci[0])}, ${fmtNum(r.advantage_ci[1])})`),
            el("td", {}, `${r.confident_better ?? "—"} / ${r.confident_worse ?? "—"}`),
            el("td", {}, `${fmtNum(r.always_take_per_state, 3)} / ${fmtNum(r.oracle_per_state, 3)}`),
            el("td", {}, r.selection_auc === null || r.selection_auc === undefined ? "—" : fmtNum(r.selection_auc)),
            el("td", { class: "mono" }, r.file)))))));
    if (focusFolder) $("evals").querySelector("tr.sel")?.scrollIntoView({ block: "nearest" });
}

// ---- evaluation queue: the Lab's own job system. Capability evaluations are jobs of kind capability_eval in /api/state (eval_jobs); cancel (stop), remove and the
// terminal come from /api/jobs/<id>/... and the Lab terminal, exactly as on Runs. Finished jobs stay listed until removed; their results are kept either way. ------

const JOB_STATUS = { queued: "queued", running: "running", done: "completed", failed: "failed", stopped: "cancelled" };
const analysisOfJob = (j) => {
    const i = j.info || {};
    if (j.kind === "evaluate") return i.extended_evaluation ? "Extended model eval" : "Model suite eval";
    return i.analysis === "hybrid" ? "Hybrid PPO selection" : "Capability vs Standard PPO";
};
function analysisOfResult(r) {
    if (r.request && r.request.kind === "hybrid_selection") return "Hybrid PPO selection";
    if (r.request) return "Capability vs Standard PPO";
    return r.policy_selects ? "Hybrid PPO selection" : "Capability vs Standard PPO";      // a result from the command line: told apart by whether the policy selects
}
const ckLabel = (c) => (c === null || c === undefined || c === "" || c === "final" ? "final model" : `${fmt.int(c)} steps`);
const jobParam = qsp.get("job");
let focusFolder = null, evalJobs = [], eqSig = null;
const jobSeen = new Map();

function jobFolder(j) { return (j.info && j.info.out ? j.info.out : "").split("/").pop(); }

function jobProgress(j) {
    if (j.status === "queued") return { text: `queued ${fmt.time(j.created)}` };
    if (j.status === "done") return { text: "results saved" };
    if (j.status === "stopped") return { text: "cancelled before it finished" };
    const lines = (j.log_tail || []).filter((l) => l.trim());
    if (j.status === "failed") return { text: j.error || (lines.length ? lines[lines.length - 1].trim().slice(0, 160) : `exit code ${j.exit_code}`), bad: true };
    for (let i = lines.length - 1; i >= 0; i--) {
        // Suite-aware format: "[evaluate] 5/61 episodes (  8.2%) | suite=sto_fixed (5/30) | elapsed 00:10 | ETA unknown (suite ~00:50; 1 suite remaining) | ..."
        const sm = lines[i].match(/\[evaluate[^\]]*\]\s+(\d+)\/(\d+)\s+episodes\s+\(\s*([\d.]+)%\)\s*\|\s*suite=([^\s|]+)\s+\((\d+\/\d+)\)\s*\|\s*elapsed\s+([^|]+)\|\s*ETA\s+([^|]+)(?:\|\s*(.*))?/);
        if (sm) {
            const pct = Math.min(100, Math.round(Number(sm[3])));
            const tail = sm[8] ? ` · ${sm[8].trim()}` : "";
            return { pct, text: `${sm[1]}/${sm[2]} games · ${sm[4]} (${sm[5]}) · ETA ${sm[7].trim()}${tail}`.slice(0, 180) };
        }
        // Legacy format: "[evaluate] 3/31 episodes (  9.7%) | elapsed 00:45 | ETA 07:00 | suite=sto_fixed ..."
        const em = lines[i].match(/\[evaluate[^\]]*\]\s+(\d+)\/(\d+)\s+episodes\s+\(\s*([\d.]+)%\)\s*\|\s*elapsed\s+([^|]+)\|\s*ETA\s+([^|]+)(?:\|\s*(.*))?/);
        if (em) {
            const pct = Math.min(100, Math.round(Number(em[3])));
            const tail = em[6] ? ` · ${em[6].trim()}` : "";
            return { pct, text: `${em[1]}/${em[2]} games · ETA ${em[5].trim()}${tail}`.slice(0, 180) };
        }
        // "  <capability>: 15/60 different decisions simulated, 12s"
        const m = lines[i].match(/(\d+)\/(\d+) different decisions simulated/);
        if (m) return { text: lines[i].trim().slice(0, 140), pct: Math.round(100 * Number(m[1]) / Math.max(1, Number(m[2]))) };
    }
    return { text: lines.length ? lines[lines.length - 1].trim().slice(0, 140) : (j.kind === "evaluate" ? "starting: loading model and evaluation suites" : "starting: playing the games that sample the states") };
}

async function jobAct(j, action) {
    try { await api(`jobs/${j.id}/${action}`, {}); } catch (e) { toast(e.message); }
    refreshQueue();
}

function viewResults(j) {
    if (j.kind === "evaluate") {
        load().then(() => $("mev-panel").scrollIntoView({ behavior: "smooth", block: "start" })).catch((e) => toast(e.message));
        return;
    }
    focusFolder = jobFolder(j);
    loadEvaluations().then(() => $("ev-panel").scrollIntoView({ behavior: "smooth", block: "start" })).catch((e) => toast(e.message));
}

function queueRow(j) {
    const i = j.info || {}, p = jobProgress(j);
    const actions = [terminalButton({ job: j.id })];
    if (j.status === "done") actions.unshift(el("button", { class: "small primary", type: "button", "data-act": "results", onclick: () => viewResults(j) }, "View results"));
    if (j.status === "running") { const stop = el("button", { class: "small danger", type: "button", "data-act": "cancel" }, "Cancel"); armedClick(stop, () => jobAct(j, "stop")); actions.push(stop); }
    else actions.push(el("button", { class: "small", type: "button", "data-act": "remove", onclick: () => jobAct(j, "remove") }, "Remove"));
    const elapsed = j.started ? fmt.dur((j.finished || Date.now() / 1000) - j.started) : "—";
    const detailCell = j.kind === "evaluate"
        ? el("td", {},
            i.max_episode_steps ? el("span", { class: i.extended_evaluation ? "badge running" : "tag" },
                `${i.extended_evaluation ? "Extended · " : ""}${fmt.int(i.max_episode_steps)} steps`) : "—",
            i.partial_evaluation && Array.isArray(i.suites)
                ? el("span", { class: "badge diag", style: "margin-left:4px" }, `${i.suites.join(", ")}${i.total_episodes ? ` (${i.total_episodes}g)` : ""}`)
                : (i.total_episodes ? el("span", { class: "hint" }, ` · ${i.total_episodes}g`) : null),
            i.record_replay ? el("span", { class: "hint" }, " · +replay") : null)
        : el("td", { class: "mono", title: i.capability_name || "" }, i.capability || (i.analysis === "hybrid" ? "the run's own capabilities" : "—"));
    return el("tr", { "data-job": j.id, class: jobParam && String(j.id) === jobParam ? "sel" : "" },
        el("td", {}, analysisOfJob(j)),
        el("td", {}, j.kind === "evaluate" ? `${j.name} · ${ckLabel(i.checkpoint)}` : (i.policy_run ? `${i.policy_run} · ${ckLabel(i.checkpoint)}` : j.name)),
        detailCell,
        el("td", {}, el("span", { class: `badge ${j.status}` }, JOB_STATUS[j.status] || j.status)),
        el("td", { class: p.bad ? "bad-text" : "" },
            p.pct !== undefined ? el("div", { class: "progress eq-bar", role: "progressbar", "aria-valuenow": p.pct, "aria-valuemin": 0, "aria-valuemax": 100 }, el("div", { style: `width:${p.pct}%` })) : null,
            el("span", { class: "hint" }, p.text)),
        el("td", { class: "num" }, elapsed),
        el("td", {}, el("div", { class: "actions" }, actions)));
}

function renderQueue() {
    const jobs = evalJobs;
    const live = jobs.filter((j) => j.status === "queued" || j.status === "running").length;
    $("eq-count").textContent = jobs.length ? `${live} active · ${jobs.length - live} finished` : "";
    $("eq-clear").hidden = live === jobs.length;
    if (!jobs.length) {
        $("eq").replaceChildren(el("div", { class: "empty" }, "No evaluations queued. Queue one above; it appears here with its progress and ETA, and its results are added below when it finishes."));
        return;
    }
    $("eq").replaceChildren(el("table", { class: "data compact eq-table" },
        el("thead", {}, el("tr", {}, ...["evaluation", "policy · checkpoint", "details", "status", "progress", "elapsed", ""].map((h) => el("th", {}, h)))),
        el("tbody", {}, ...jobs.map(queueRow))));
}

async function refreshQueue() {
    let st;
    try { st = await api("state"); } catch { return; }
    evalJobs = (st.eval_jobs || []).filter((j) => j.kind === "capability_eval" || j.kind === "evaluate").sort((a, b) => b.id - a.id);
    let capCompleted = false, modelCompleted = false;
    for (const j of evalJobs) {                                                    // a job that has just completed: its results are new
        if (jobSeen.has(j.id) && jobSeen.get(j.id) !== "done" && j.status === "done") {
            if (j.kind === "evaluate") modelCompleted = true;
            else capCompleted = true;
        }
        jobSeen.set(j.id, j.status);
    }
    const sig = JSON.stringify(evalJobs.map((j) => [j.id, j.status, (j.log_tail || []).slice(-1)[0], j.finished])) + (evalJobs.some((j) => j.status === "running") ? Math.floor(Date.now() / 3000) : "");
    if (sig !== eqSig) { eqSig = sig; renderQueue(); }
    if (capCompleted) loadEvaluations().catch((e) => toast(e.message));
    if (modelCompleted) api("runs").then((r) => { MODEL_RUNS = r.runs || []; renderModelEvaluations(); }).catch((e) => toast(e.message));
}

$("eq-clear").addEventListener("click", async () => {
    for (const j of evalJobs.filter((x) => x.status === "done" || x.status === "failed" || x.status === "stopped")) { try { await api(`jobs/${j.id}/remove`, {}); } catch { /* already gone */ } }
    refreshQueue();
});
setInterval(() => { if (!document.hidden) refreshQueue(); }, 2000);

// ---- start ----------------------------------------------------------------------------------------------------------------------------------------------

async function load() {
    const runsResp = api("runs").catch(() => ({ runs: [] }));
    [OVERVIEW, OPTIONS] = await Promise.all([api("capabilities/overview"), api("capabilities/options")]);
    MODEL_RUNS = (await runsResp).runs || [];
    try { CAPSETS = (await api("capsets")).sets; } catch { CAPSETS = []; }
    fillModelRuns();
    renderModelEvaluations();
    fillOptions();
    fillEvalLibraries();
    await loadEvaluations();
}

$("refresh").addEventListener("click", () => load().catch((e) => toast(e.message)));
$("ev-all").addEventListener("click", () => { evalFilter = null; loadEvaluations(); });
$("e-lib").addEventListener("change", () => fillEvalVersions());
$("e-ver").addEventListener("change", readEvalPick);
$("m-steps").addEventListener("input", refreshModelPlan);
$("m-replay").addEventListener("change", () => {
    $("m-replay-sel-wrap").hidden = !$("m-replay").checked;
    refreshModelPlan();
});
$("m-replay-sel").addEventListener("change", refreshModelPlan);
document.querySelectorAll("[data-step-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
        const p = btn.dataset.stepPreset;
        const r = selectedModelRun();
        $("m-steps").value = p === "default" ? String(modelDefaultSteps(r)) : p;
        refreshModelPlan();
    });
});
$("m-queue").addEventListener("click", async () => {
    try {
        const j = await api("evaluate", modelEvalBody());
        msg("m-msg", `Queued evaluation job ${j.id}. Follow progress and ETA in the Evaluation queue below.`);
        refreshQueue();
    } catch (e) { msg("m-msg", e.message, true); }
});

$("e-queue").addEventListener("click", async () => {
    try {
        const j = await api("capabilities/evaluate", { library: $("e-ref").dataset.library, ref: $("e-ref").dataset.ref, run: $("e-run").value, checkpoint: $("e-ck").value,
                                                       games: Number($("e-games").value), different_states: Number($("e-states").value), seed: Number($("e-seed").value) });
        msg("e-msg", `Queued job ${j.id}. Follow it in the Evaluation queue below; its results are added when it finishes.`);
        refreshQueue();
    } catch (e) { msg("e-msg", e.message, true); }
});
$("h-queue").addEventListener("click", async () => {
    try {
        const j = await api("capabilities/evaluate", { kind: "hybrid", run: $("h-run").value, checkpoint: $("h-ck").value, games: Number($("e-games").value),
                                                       different_states: Number($("e-states").value), seed: Number($("e-seed").value) });
        msg("h-msg", `Queued job ${j.id}. Follow it in the Evaluation queue below; its results are added when it finishes.`);
        refreshQueue();
    } catch (e) { msg("h-msg", e.message, true); }
});

load().then(() => {                                                 // ?library=&ref= (a registered capability's Evaluate link) preselects that capability
    const lib = qsp.get("library"), ref = qsp.get("ref");
    if (lib && libOf(lib)) { $("e-lib").value = lib; fillEvalVersions(ref || undefined); $("eval-cap").scrollIntoView({ block: "nearest" }); }
}).catch((e) => { $("evals").replaceChildren(el("div", { class: "msg bad" }, `Could not load the evaluation workspace: ${e.message}`)); })
    .then(refreshQueue)
    .then(() => {                                                   // ?job=<id> (Runs, Overview): the queue at that job, and its results when it finished
        if (!jobParam) return;
        const j = evalJobs.find((x) => String(x.id) === jobParam);
        if (j && j.status === "done") viewResults(j);
        else $("eq")?.querySelector("tr.sel")?.scrollIntoView({ block: "center" });
    });
