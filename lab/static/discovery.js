// SkillForge Lab Discovery page: builds `python -m skillforge.discovery ...` commands, queues them, and shows what the runs record
// (events.jsonl, result.json, candidate evaluations). Options, defaults and validation come from the server (lab/discovery.py), which
// takes them from skillforge.discovery and the configs/discovery*.toml files; nothing here decides what is discovered or accepted.
(function () {
    let OPT = null;             // /api/discovery/options
    let lastPlan = null;
    let validateSeq = 0;
    let detailDir = null;       // run directory shown in the detail panel
    const openLogs = new Set();
    const TOOL_LABEL = { evidence: "evidence", references: "reference library", manifest: "manifest" };

    const val = (id) => $(id).value;
    const mode = () => document.querySelector('input[name="mode"]:checked')?.value;
    const capType = () => document.querySelector('input[name="cap-type"]:checked')?.value;
    const preset = () => OPT.presets.find((p) => p.file === val("preset"));
    const modeInfo = () => OPT.modes.find((x) => x.key === mode());
    const vocab = () => preset()?.vocabulary || (preset()?.strategic_vocabulary ? "strategic" : "original");
    const tables = () => (vocab() === "strategic" ? OPT.strategic : vocab() === "navigation" && OPT.navigation ? OPT.navigation
        : { situations: OPT.situations, metrics: OPT.metrics, compatible: OPT.compatible });
    const text = (v) => (v && typeof v === "object" ? v.description || v.help || JSON.stringify(v) : v || "");

    // knowledge bundles that fit the capability type and the approach (research bundles only where human research belongs)
    function fillKnowledge(prefer) {
        const kind = capType(), m = modeInfo();
        const ok = OPT.knowledge.filter((k) => { const i = OPT.knowledge_info[k] || {}; return (!i.capability_kind || i.capability_kind === kind) && (!i.research || m?.research); });
        const keep = prefer || val("knowledge");
        // the identifier with a short description (the first clause of the bundle's help); the full help is in the tooltip
        const descOf = (k) => { const h = (OPT.knowledge_info[k]?.help || "").split(/[:;(]|\.\s|\.$/)[0].trim(); return h.length > 52 ? h.slice(0, 50).trimEnd() + "…" : h; };
        options($("knowledge"), ok.map((k) => [k, `${k}${descOf(k) ? " · " + descOf(k) : ""}${OPT.knowledge_info[k]?.research ? " · research" : ""}`]), keep);
        if (!ok.includes($("knowledge").value) && ok.length) $("knowledge").value = ok.includes(preset()?.defaults.knowledge) ? preset().defaults.knowledge : ok[0];
        const hidden = OPT.knowledge.filter((k) => !ok.includes(k));
        $("knowledge-help").textContent = `${val("knowledge")}: ${OPT.knowledge_info[val("knowledge")]?.help || ""}` +
            (hidden.length ? ` Not offered here: ${hidden.join(", ")} (${kind === "predictive" ? "reactive bundles" : "predictive bundles"} do not fit ${kind} capabilities` +
                `${m?.research ? "" : "; research bundles only go with the knowledge-guided and combined methodologies"}).` : "");
        showKnowledge();
    }

    // objective inputs that fit the configuration's objective vocabulary (original situation + metric, or the strategic tables)
    function fillVocabularyInputs() {
        const v = vocab(), t = tables();
        const cats = OPT.catalogues.filter((c) => c.vocabulary === v);
        options($("objective-catalogue"), cats.length ? cats.map((c) => [c.dir, `${c.dir.replace(/^configs\/objectives\//, "")} · ${c.files} objectives`])
            : [["", `no catalogue with ${v} objectives`]], val("objective-catalogue") || preset()?.defaults.objective_catalogue);
        fillObjectives();
        const keepSit = val("o-situation");
        options($("o-situation"), Object.keys(t.situations).map((s) => [s, s]), keepSit);
        fillMetrics();
    }

    // radio cards like the Training page's policy cards (methodology, capability type): the name selects, the help icon holds the description
    function choiceCards(host, name, items, selected) {
        host.replaceChildren(...items.map((it) => {
            const tip = `tip-${name}-${it.key}`;
            return el("div", { class: `choice${it.available === false ? " disabled" : ""}` },
                el("label", { title: it.available === false ? it.unavailable_reason || "" : "" },
                    el("input", { type: "radio", name, value: it.key, checked: it.key === selected, disabled: it.available === false, "aria-describedby": tip }),
                    " ", el("b", {}, it.label), it.available === false ? el("span", { class: "hint" }, " (not available)") : null),
                el("span", { class: "help-tip" },
                    el("button", { type: "button", class: "help-btn", "aria-label": `About ${it.label}`, "aria-describedby": tip, "aria-expanded": "false" }, "?"),
                    el("span", { class: "help-pop", role: "tooltip", id: tip }, it.help || "", it.available === false && it.unavailable_reason ? ` Not available: ${it.unavailable_reason}.` : "")));
        }));
    }

    function options(sel, items, keep) {
        const cur = keep ?? sel.value;
        sel.replaceChildren(...items.map(([v, label]) => el("option", { value: v }, label)));
        if (items.some(([v]) => v === cur)) sel.value = cur;
    }

    function spec() {
        const s = {
            capability_type: capType(), config: val("preset"), mode: mode(), model: val("model"), knowledge: val("knowledge"), search: val("search"),
            sampling_budget: val("sampling_budget"), shortlist: val("shortlist"), max_revisions: val("max_revisions"),
            proposals_per_revision: val("proposals_per_revision"), optimize_parameters: $("optimize_parameters").checked,
            optimizer_total_evaluations: val("optimizer_total_evaluations"), library: val("library"), backend: val("backend"),
        };
        if (s.search === "independent") s.runtime_repair = $("runtime_repair").checked;
        // every other search budget (lab/discovery.py BUDGET_FIELDS); the backend reads only those that apply to this search and approach
        for (const f of newBudgetFields()) s[f.key] = f.kind === "bool" ? $(f.key).checked : val(f.key);
        if (capType() === "reactive" && val("protocol-file")) s.protocol_file = val("protocol-file");
        const m = modeInfo();
        if (m?.several_objectives) s.max_objectives = val("max_objectives");
        // only the inputs of the chosen mode are sent: nothing from another mode can reach the agents
        if (s.mode === "failure") s.evidence = val("evidence");
        if (s.mode === "knowledge" || (s.mode === "combined" && val("research"))) s.research = val("research");
        if (s.mode === "catalogue") s.objective_catalogue = val("objective-catalogue");
        if (s.mode === "human" || s.mode === "combined") {
            if (val("objective-file")) s.objective_file = val("objective-file");
            else s.objective = { name: val("o-name").trim(), situation: val("o-situation"), metric: val("o-metric"), description: val("o-description").trim(),
                                 weakness: val("o-weakness").trim(), min_effect: val("o-effect"), min_coverage: val("o-coverage") };
        }
        return s;
    }

    // ---- form ---------------------------------------------------------------------------------------------------------

    function fillPresets(keepFile) {
        const kind = capType();
        const rows = OPT.presets.filter((p) => !p.error && p.capability_kind === kind);
        const tagOf = (p) => (p.file.startsWith("configs/discovery_user_") ? " · [your configuration]" : "")
            + (({ legacy: " · [research protocol: reference models missing]", needs_reference: " · [needs trained PPO references]" })[p.prerequisites?.status] || "");
        // human-readable names (the protocol's own label); the file name is added only where two files share a label, and is always in the
        // option's title and the Evaluation protocol help. The option values (the files) are unchanged.
        const short = (p) => p.file.replace(/^configs\//, "");
        const nameOf = (p) => p.protocol?.label || short(p);
        const dup = (p) => rows.filter((q) => nameOf(q) === nameOf(p)).length > 1;
        // two files with one label: the words of the file name that the label does not already say (discovery_ppo_speedrun -> "speedrun")
        const extra = (p) => short(p).replace(/^discovery_?|\.toml$/g, "").split("_").filter((w) => w && !nameOf(p).toLowerCase().includes(w.toLowerCase())).join(" ") || "standard";
        options($("preset"), rows.map((p) => [p.file, `${nameOf(p)}${dup(p) ? ` (${extra(p)})` : ""}${tagOf(p)}`]),
            keepFile || OPT.default_preset[kind]);
        for (const o of $("preset").options) { const p = rows.find((x) => x.file === o.value); o.title = `${o.value}${p?.label ? " · " + p.label : ""}`; }
        applyPreset();
    }

    // the chosen configuration file's own values fill the form; the command then carries only what you change
    function applyPreset() {
        const p = preset();
        if (!p) return;
        const d = p.defaults;
        fillKnowledge(d.knowledge);
        const avail = OPT.backend_available || {};
        options($("backend"), OPT.backends.map((b) => [b, avail[b] === false ? `${b} (not installed: pip install -r requirements-discovery.txt)` : b]), d.backend);
        $("backend").value = avail[d.backend] === false ? "direct" : d.backend;   // a preset's backend that is not installed: the direct backend (same prompts)
        $("search").value = d.search;
        for (const k of ["sampling_budget", "shortlist", "max_revisions", "proposals_per_revision", "optimizer_total_evaluations"]) $(k).value = d[k];
        for (const f of newBudgetFields()) {
            if (d[f.key] === undefined) continue;
            if (f.kind === "bool") $(f.key).checked = !!d[f.key]; else $(f.key).value = d[f.key];
        }
        $("optimize_parameters").checked = !!d.optimize_parameters;
        $("runtime_repair").checked = !!d.runtime_repair;
        // the tie policy is a rule of the predictive skeleton: shown for predictive capabilities, held at the default for reactive ones
        $("tie-policy-wrap").hidden = capType() !== "predictive";
        if (capType() !== "predictive") $("tie_policy").value = "lowest_id";
        $("max_objectives").value = d.max_objectives;
        $("library").value = d.library;
        if (d.model && [...$("model").options].some((o) => o.value === d.model)) $("model").value = d.model;
        fillVocabularyInputs();
        syncBudgetPreset();
    }

    // ---- search budget presets (Quick, Extended, Deep, Custom) and the estimate ----------------------------------------

    const budgetSupported = () => Array.isArray(OPT?.budget_fields) && !!OPT?.budget_presets;
    const newBudgetFields = () => (budgetSupported() ? OPT.budget_fields.filter((f) => !f.required) : []);
    const budgetKeys = () => new Set((OPT?.budget_fields || []).map((f) => f.key));

    // the preset whose search-size values the fields hold for the chosen search type, or "custom"
    function matchBudgetPreset() {
        if (!budgetSupported()) return "custom";
        for (const [name, p] of Object.entries(OPT.budget_presets)) {
            const values = p[val("search")] || {};
            if (Object.entries(values).every(([k, v]) => String(val(k)).trim() !== "" && Number(val(k)) === v)) return name;
        }
        return "custom";
    }

    function syncBudgetPreset() {
        if (!budgetSupported()) return;
        $("budget-preset").value = matchBudgetPreset();
        showBudgetPresetHelp();
    }

    function applyBudgetPreset() {
        const p = OPT.budget_presets?.[val("budget-preset")];
        if (p) for (const [k, v] of Object.entries(p[val("search")] || {})) $(k).value = v;
        showBudgetPresetHelp();
    }

    function showBudgetPresetHelp() {
        if (!budgetSupported()) return;
        const p = OPT.budget_presets[val("budget-preset")];
        const labels = Object.fromEntries(OPT.budget_fields.map((f) => [f.key, f.label]));
        $("budget-preset-help").textContent = p
            ? `${p.label}: ` + Object.entries(p[val("search")] || {}).map(([k, v]) => `${labels[k] || k} ${v}`).join(", ") +
              ". Repairs, the critic, token limits and the protocol keep their configured values."
            : "Custom: the values below as you set them (no preset matches). Choose a preset to reset the search-size fields.";
    }

    function renderBudget(plan) {
        const box = $("budget-estimate");
        const b = plan?.budget;
        if (!b) {
            box.hidden = !(plan?.ok && !budgetSupported());
            box.replaceChildren(el("div", { class: "hint" }, "Budget estimate: the running Lab server predates it; it appears after the Lab is restarted."));
            return;
        }
        const t = b.total, o = b.per_objective, n = b.objectives;
        const keepOpen = !!box.querySelector("details.budget-details")?.open;      // the breakdown stays open while the form is edited
        const row = (label, key, unit) => el("tr", {}, el("td", {}, label), el("td", { class: "num" }, String(o[key])),
            el("td", { class: "num" }, el("b", {}, String(t[key]))), el("td", { class: "hint" }, unit || ""));
        const rep = b.repairs;
        const repairs = [`${rep.format_retries} format ${rep.format_retries === 1 ? "retry" : "retries"} per reply`,
            rep.duplicate_retries !== null ? `${rep.duplicate_retries} duplicate ${rep.duplicate_retries === 1 ? "retry" : "retries"} per proposal` : null,
            rep.objective_retries !== null ? `${rep.objective_retries} objective ${rep.objective_retries === 1 ? "retry" : "retries"}` : null,
            rep.runtime_repair ? "runtime repair on (within the candidate budget)" : null].filter(Boolean).join(" · ");
        const shape = b.search === "independent"
            ? `independent sampling · shortlist ${b.shortlist}`
            : `critic refinement · ${b.revision_rounds} rounds (1 + ${b.revision_rounds - 1} revisions) × ${b.proposals_per_round} ${b.proposals_per_round === 1 ? "proposal" : "proposals"} per round`;
        box.hidden = false;
        // three run maxima as tiles; the full breakdown (per objective and per run, repairs, replies) is in the expandable section below them
        const tile = (label, key) => el("div", { class: "budget-tile", "data-key": key }, el("div", { class: "v" }, String(t[key])), el("div", { class: "k" }, label));
        box.replaceChildren(
            el("div", { class: "budget-tiles" },
                el("div", { class: "budget-head" }, el("b", {}, "Budget estimate"), el("span", { class: "hint" }, "maximum per run · upper bounds, not expected use")),
                tile("LLM calls", "llm_calls"), tile("Candidates", "candidates"), tile("Full evaluations", "full_evaluations"),
                el("div", { class: "budget-shape hint" }, `${shape} · ${n} ${n === 1 ? "objective" : "objectives"}`)),
            el("details", { class: "advanced budget-details", id: "budget-details", open: keepOpen || undefined }, el("summary", {}, "Budget details"),
            el("div", { class: "budget-title", style: "margin-top:6px" }, `Budget estimate · ${shape} · ${n} ${n === 1 ? "objective" : "objectives"} (${b.objectives_note})`),
            el("table", { class: "data compact" },
                el("thead", {}, el("tr", {}, ["", "per objective", "run maximum", ""].map((h) => el("th", {}, h)))),
                el("tbody", {},
                    row("LLM calls", "llm_calls", `curriculum ${t.curriculum_calls} · programmer ${t.programmer_calls} · critic ${t.critic_calls}`),
                    row("Candidates", "candidates", b.search === "independent" ? "samples (each takes at least one call)" : "proposals, duplicates included"),
                    row("Full evaluations", "full_evaluations", "by the configured protocol"),
                    b.search === "independent" ? row("Optimiser evaluations", "optimizer_evaluations", "development evidence only") : null)),
            el("div", { class: "hint" }, `Repairs: ${repairs}. Replies up to ${b.max_tokens < 0 ? "no token limit" : b.max_tokens + " tokens"} in a ${b.num_ctx}-token context. ` +
                "All figures are upper bounds computed by the backend from the configuration the run loads; a run stops at its first accepted candidate.")));
    }

    // ---- what the choices mean: methodology inputs, protocol, objective, knowledge, evidence -----------------------------

    // a compact label/value table (Methodology details, Protocol details); rows without a value are left out
    const kvRows = (table, rows) => table.replaceChildren(el("tbody", {}, rows.filter(([, v]) => v !== null && v !== undefined && v !== "")
        .map(([k, v, id]) => el("tr", {}, el("th", { scope: "row" }, k), el("td", id ? { id } : {}, v)))));
    // replaceChildren without the absent parts (replaceChildren itself would print null as text)
    const fill = (host, ...kids) => host.replaceChildren(...kids.flat().filter((k) => k !== null && k !== undefined && k !== false && k !== ""));

    function showAgents() {
        const m = modeInfo(), a = m?.agents || {};
        kvRows($("mode-agents"), [["Methodology", m ? m.help : ""], ["Objective", a.objective], ["Curriculum agent receives", a.curriculum],
            ["Programmer agent receives", a.programmer], ["Critic agent receives", a.critic], ["Not given", a.withheld], ["Next step", NEXT[mode()]]]);
        // concise helper text: who sets the objective in this methodology
        const who = { autonomous: "Chosen by the curriculum agent; nothing to set here.",
                      failure: "Chosen by the curriculum agent from the policy's measured weaknesses (Failure evidence).",
                      knowledge: "Chosen by the curriculum agent, informed by the research findings (Knowledge bundle).",
                      catalogue: "The catalogue's objective statements, pursued in file order.",
                      human: "Choose an objective or describe your own; the LLM still designs the strategy and writes the capability.",
                      combined: "Choose an objective or describe your own; research from a research bundle reaches the programmer and critic." }[mode()] || "";
        $("objective-who").textContent = who;
    }

    // a small help icon with its tooltip, for help built here (the same markup as common.js helpTip, with a stable id)
    const tipOf = (id, about, ...content) => el("span", { class: "help-tip" },
        el("button", { type: "button", class: "help-btn", "aria-label": `About ${about}`, "aria-describedby": id, "aria-expanded": "false" }, "?"),
        el("span", { class: "help-pop", role: "tooltip", id }, ...content));

    function showProtocol() {
        const p = preset()?.protocol;
        // Protocol details: a label/value table (the capability type and configuration row below it, #cap-help, is static and filled by showMode)
        $("preset-file").textContent = preset()?.file || "";
        if (!p) { $("protocol-card").replaceChildren(); kvRows($("protocol-info"), []); $("protocol-unavailable").textContent = ""; return; }
        const refs = p.references?.length ? el("div", {}, el("ul", { style: "margin:2px 0;padding-left:18px" }, p.references.map((r) =>
            el("li", { class: "mono" }, `${r.name}: ${r.run}${r.checkpoint ? " @" + r.checkpoint : ""}${r.sha256 ? " · sha " + r.sha256.slice(0, 12) : " · not pinned"}`))),
            el("div", { class: "hint" }, p.references_note)) : null;
        const pre = preset()?.prerequisites;
        const need = pre?.mode_inputs?.[mode()];
        const items = pre?.items?.length ? el("ul", { style: "margin:4px 0;padding-left:18px" }, pre.items.map((i) =>
            el("li", {}, el("span", { class: `badge ${i.ok ? "done" : "failed"}` }, i.ok ? "present" : i.status), " ", el("span", { class: "mono" }, `${i.name}: ${i.path}`), ` — ${i.text}`))) : null;
        const needLine = need ? el("div", { class: "hint", style: "margin-top:4px" }, `${modeInfo()?.label || mode()} discovery also needs ${need.needs}. `, el("a", { href: need.link[1] }, need.link[0])) : null;
        const links = pre?.links?.length ? el("div", { class: "actions", style: "margin-top:6px" }, pre.links.map(([t, h]) => el("a", { class: "btn small", href: h }, t))) : null;
        // all prerequisites present: a compact status (the details in its help); anything missing: the full box with what is missing and how to get it
        const prereq = !pre ? null : pre.ready
            ? el("div", { class: "prereq-ok", id: "prereq-card", "data-status": pre.status },
                el("span", { class: "badge done" }, "Ready to run"),
                tipOf("tip-prereq", "the prerequisites", el("p", {}, pre.label), items, pre.how ? el("p", {}, pre.how) : null),
                needLine, links)
            : el("div", { class: "msg warn", id: "prereq-card", "data-status": pre.status }, el("b", {}, "Prerequisites: "), pre.label, items,
                pre.how ? el("div", { class: "hint", style: "margin-top:4px" }, pre.how) : null, needLine, links);
        // visible: prerequisites and the evaluation limitations (multi-step evaluation, development screening only); the protocol is named by the select
        fill($("protocol-card"), prereq,
            p.single_step ? null : el("div", { class: "msg warn proto-warn" }, el("b", {}, "Multi-step evaluation: "),
                "the measured benefit comes from a longer activation than a single-step hybrid policy uses. ", tipOf("tip-multistep", "multi-step evaluation", p.hybrid_note)),
            p.screen_only ? el("div", { class: "msg warn proto-warn" }, "Development screening only: no confirmatory seed is used.") : null);
        kvRows($("protocol-info"), [
            ["Protocol", `${p.label} · ${p.family}`], ["Measures", p.measures], ["Compared against", p.baseline], ["Candidate during evaluation", p.execution],
            [p.single_step ? "Single-step evaluation" : "Multi-step evaluation", el("span", { class: p.single_step ? "" : "warn-text" }, p.hybrid_note)],
            ["Comparison policies", refs ? el("div", {}, el("div", { class: "hint" }, "The PPO the capability must improve on; they also generate the branch states."), refs) : null],
            ["Objective vocabulary", vocab() === "strategic" ? "Strategic: delayed outcomes on simulated futures (survival, escape room, ghosts eaten, safe pellets, stranded pellets)."
                : vocab() === "navigation" ? `Navigation (nav-v1): outcomes of the capability executed as an option for ${(p.measured_durations || []).join(", ") || "1, 5, 20"} steps `
                    + "(steps to food, time in cleared areas, corridor progress, oscillation, pellets), against a random option of the same length; no one-step proxy."
                    + (p.screen_only ? " Development screening only: no confirmatory seed is used." : "")
                : "Original: one-step distance metrics (danger, pellet, frightened-ghost, power-pellet distance)."],
            ["Configuration file", el("span", { class: "mono" }, preset().file)]]);
        // the protocols of the other capability type: explained in the Evaluation protocol's help
        const other = OPT.presets.filter((x) => !x.error && x.capability_kind !== capType());
        $("protocol-unavailable").textContent = other.length ? `Not offered for ${capType()} capabilities: ${other.map((x) => `${x.protocol?.label || x.file} (${x.file.replace(/^configs\//, "")})`).join(", ")}. `
            + `They judge ${capType() === "reactive" ? "predictive scoring functions" : "reactive skills"}; choose that capability type to use them.` : "";
    }

    const cache = {};
    async function cached(key, path) {
        if (!(key in cache)) cache[key] = api(path).catch((e) => ({ error: e.message }));
        return cache[key];
    }

    async function showKnowledge() {
        const k = val("knowledge");
        if (!k) return;
        const d = await cached(`kb:${k}`, `discovery/knowledge?bundle=${encodeURIComponent(k)}`);
        if (val("knowledge") !== k) return;
        if (d.error) { $("knowledge-detail").replaceChildren(el("div", { class: "msg bad" }, d.error)); return; }
        const roles = Object.entries(d.roles).filter(([, r]) => r.entries.length);
        fill($("knowledge-detail"),
            d.note ? el("div", { class: "hint" }, d.note) : null,
            roles.length ? el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, ["agent", "provides", "sections (bundles.toml)", "budget"].map((h) => el("th", {}, h)))),
                el("tbody", {}, roles.map(([role, r]) => el("tr", {}, el("td", {}, role), el("td", {}, r.provides.join(", ")),
                    el("td", { class: "hint", style: "font-size:11.5px" }, r.entries.join(" · ")), el("td", { class: "num" }, r.budget_tokens ? `${r.budget_tokens} tokens` : "—"))))) : null,
            d.needs_large_context ? el("div", { class: "hint warn-text" }, "Needs a large context window (llm.num_ctx = 20480 in the configuration).") : null,
            el("div", { class: "hint" }, `${d.file}${d.api_doc ? " · API text " + d.api_doc : ""}. Identifiers and contents are versioned; some are pinned by tests.`));
    }

    async function showEvidence() {
        const f = val("evidence");
        // failure-driven discovery needs an evidence file: say so where it is chosen (the server refuses the run without one, as before)
        const missing = mode() === "failure" && !f;
        $("evidence-missing").hidden = !missing;
        $("evidence-missing").replaceChildren(...(missing ? [el("div", { class: "msg warn" }, OPT.evidence.length
            ? "Failure-driven discovery needs an evidence file. Choose one above."
            : ["Failure-driven discovery needs an evidence file, and there is none yet. Generate one with ", el("a", { href: "/library.html" }, "Analyze weaknesses"),
               " on a trained Standard PPO model in the Model Library."])] : []));
        if (!f || mode() !== "failure") { $("evidence-view").replaceChildren(); return; }
        const d = await cached(`ev:${f}`, `discovery/evidence?file=${encodeURIComponent(f)}`);
        if (val("evidence") !== f) return;
        if (d.error) { $("evidence-view").replaceChildren(el("div", { class: "msg bad" }, d.error)); return; }
        const prim = d.policies?.[d.primary] || {}, ctl = d.policies?.controller || {};
        const ref = (d.references || [])[0] || {};
        const r2 = (v) => (v === null || v === undefined ? "—" : typeof v === "number" ? (Math.round(v * 100) / 100).toString() : String(v));
        const row = (k, a, b) => el("tr", {}, el("td", { class: "key" }, k), el("td", { class: "num" }, r2(a)), el("td", { class: "num" }, r2(b)));
        const src = (ref.run || "").replace(/^runs\//, "");
        const ck = ref.checkpoint === null || ref.checkpoint === undefined || ref.checkpoint === "" ? "final model" : `checkpoint ${fmt.steps(Number(ref.checkpoint))} (${fmt.int(Number(ref.checkpoint))} steps)`;
        // who is who: the source policy and its checkpoint (this file), the evaluation baseline (the protocol). The trained policy is in the tooltip.
        // The details stay as the user left them when the view is redrawn (every form change redraws it); collapsed at first.
        const prev = document.getElementById("evidence-details");          // made by this function, so it is not in discovery.html
        const wasOpen = !!prev?.open && prev.dataset.file === f;
        fill($("evidence-view"),
            el("div", { class: "kv-small ev-roles" },
                el("div", {}, "Source policy"),
                el("div", {}, el("b", {}, src || ref.run || "?"), ref.reward_objective ? ` · ${ref.reward_objective} reward` : "",
                    src ? [" · ", el("a", { href: `/library.html?id=${encodeURIComponent("local:" + src)}&analyze=1`, title: "this model's weakness analysis and its other evidence files" }, "Model Library")] : null),
                el("div", {}, "Model checkpoint"), el("div", {}, ck),
                el("div", {}, "Measured from"), el("div", {}, `${d.games} matched games beside the pathfinding controller, seed ${d.seed}`),
                el("div", {}, "Evaluation baseline"),
                el("div", {}, `set by the evaluation protocol (${preset()?.protocol?.label || "Capability and protocol"}), not by this file`)),
            el("details", { class: "advanced", id: "evidence-details", "data-file": f, open: wasOpen },
                el("summary", {}, `Policy versus controller${d.objective_candidates?.length ? ` and ranked objective pairs (${d.objective_candidates.length})` : ""}`),
                el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, el("th", {}, "measure"), el("th", { class: "num" }, d.primary), el("th", { class: "num" }, "controller"))),
                    el("tbody", {}, row("deaths per 1000 steps", prim.deaths_per_1000_steps, ctl.deaths_per_1000_steps), row("pellets per 1000 steps", prim.pellets_per_1000_steps, ctl.pellets_per_1000_steps),
                        row("ghosts eaten per 1000 steps", prim.ghosts_eaten_per_1000_steps, ctl.ghosts_eaten_per_1000_steps), row("level completion rate", prim.level_completion_rate, ctl.level_completion_rate),
                        row("median step of first death", prim.first_death_step_median, ctl.first_death_step_median))),
                d.objective_candidates?.length ? [el("div", { class: "hint ev-sub" }, "Ranked objective pairs: the curriculum's schedule"),
                    el("table", { class: "data compact" }, el("tbody", {}, d.objective_candidates.map((o) => el("tr", {}, el("td", {}, `${o.situation} / ${o.metric}`),
                        el("td", { class: "num" }, r2(o.score)), el("td", { class: "hint" }, o.why || "")))))] : null,
                el("div", { class: "hint" }, d.note)));
    }

    async function showResearch() {
        const f = val("research");
        if (!f || !["knowledge", "combined"].includes(mode())) { $("research-view").replaceChildren(); return; }
        const d = await cached(`rs:${f}`, `discovery/research?file=${encodeURIComponent(f)}`);
        if (val("research") !== f) return;
        $("research-view").replaceChildren(d.error ? el("div", { class: "msg bad" }, d.error)
            : el("details", { class: "advanced" }, el("summary", {}, "Contents (given verbatim to the curriculum agent)"), el("pre", { class: "json" }, JSON.stringify(d.content, null, 1))));
    }

    function defOf(kind, key) {
        const t = tables();
        const x = (kind === "situation" ? t.situations : t.metrics)[key];
        return text(x);
    }

    function objectiveStatement(o) {
        const kv = (k, v) => [el("div", {}, k), el("div", {}, v ?? "—")];
        return el("div", { class: "variant" },
            el("div", { class: "variant-name" }, o.name || o.file, o.catalogue_meta?.id ? el("span", { class: "hint" }, ` · ${o.catalogue_meta.id}`) : null,
               o.strategy ? el("span", { class: `grade ${o.strategy.grade}`, style: "margin-left:8px" }, gradeLabel(o.strategy.grade)) : null),
            el("div", { class: "kv-small" }, ...kv("What to accomplish", o.description), ...kv("Weakness addressed", o.weakness),
                ...kv("Situation", `${o.situation}: ${defOf("situation", o.situation)}`), ...kv("Metric (intended outcome)", `${o.metric}: ${defOf("metric", o.metric)}`),
                ...kv("Thresholds", `min effect ${o.min_effect ?? "—"} · min coverage ${o.min_coverage ?? "—"}`),
                ...kv("Fits", o.vocabulary === "strategic" ? "predictive capabilities with the strategic protocol" : o.vocabulary === "navigation" ? "predictive capabilities with the option-navigation protocol (nav-v1; development screening only)" : o.vocabulary === "original" ? "the original one-step protocols (reactive or predictive)" : "no protocol (does not parse)"),
                ...(o.strategy ? kv("What the metric establishes", o.strategy.reading) : [])),
            el("div", { class: "hint mono" }, o.file));
    }

    const gradeLabel = (g) => ({ measured: "outcome measured", proxy: "outcome proxy", missing: "not measurable yet" }[g] || g);

    function showObjective() {
        const f = val("objective-file");
        const o = OPT.objectives.find((x) => x.file === f);
        const hidden = OPT.objectives.filter((x) => x.vocabulary !== vocab()).length;
        const wasOpen = !!$("objective-view").querySelector("details")?.open;      // the statement preview stays open while the form is edited
        fill($("objective-view"), o ? el("details", { class: "advanced", id: "objective-preview", open: wasOpen || undefined },
                el("summary", {}, `Objective statement: ${o.name || o.file}`), objectiveStatement(o)) : el("div", { class: "hint" }, "Describe your own objective below."),
            hidden ? el("div", { class: "hint" }, `${hidden} objective statement(s) are not listed: they use the ${vocab() === "strategic" ? "original" : "strategic"} vocabulary, which this protocol cannot measure`
                + `${vocab() === "strategic" ? "" : " (use Advanced gameplay strategies below to switch to the strategic protocol)"}.`) : null);
    }

    function showCatalogue() {
        const dir = val("objective-catalogue");
        const rows = OPT.objectives.filter((o) => dir && o.file.startsWith(dir + "/"));
        const other = OPT.catalogues.filter((c) => c.vocabulary !== vocab());
        fill($("catalogue-view"), rows.length ? el("details", { class: "advanced", id: "catalogue-preview" }, el("summary", {}, `Objective statements (${rows.length}), pursued in this order`),
            el("div", { class: "table-wrap" }, el("table", { class: "data compact obj-table" }, el("tbody", {}, rows.map((o) => el("tr", {}, el("td", { class: "mono" }, o.name), el("td", {}, o.description || ""),
                el("td", { class: "hint" }, `${o.situation} / ${o.metric}`))))))) : null,
            other.length ? el("div", { class: "hint" }, `Not offered with this protocol: ${other.map((c) => c.dir.replace(/^configs\/objectives\//, "")).join(", ")}. Their objectives use the `
                + `${vocab() === "strategic" ? "original one-step" : "strategic"} vocabulary${vocab() === "strategic" ? "" : ", which needs the predictive capability type with the strategic protocol"}.`) : null);
    }

    // the strategies table: each strategy, the objective statement that expresses it, and what its metric establishes
    function showStrategies() {
        const S = OPT.strategies;
        if (!S) return;
        $("strategy-note").textContent = S.requires + " Grades: \"outcome measured\" = the metric is the intended outcome; \"outcome proxy\" = it measures a consequence, so a "
            + "capability can pass without showing the named behaviour; \"not measurable yet\" = no objective or metric exists.";
        // four columns so the table reads in the Strategic objective card: the strategy with what measures it (situation / metric) and its
        // horizon · commit under the name, the grade, what the metric establishes, and Use
        $("strategy-table").replaceChildren(el("thead", {}, el("tr", {}, ["strategy · measured by · horizon/commit", "grade", "what it establishes", ""].map((h) => el("th", {}, h)))),
            el("tbody", {}, S.strategies.map((s) => {
                const p = s.pairs[0], st = s.settings[0];
                const use = s.files[0] ? el("button", { class: "small", type: "button", title: "Human-directed discovery of this objective with the strategic protocol",
                    onclick: () => useObjective(s.files[0]) }, "Use") : el("span", { class: "hint" }, "—");
                return el("tr", { class: s.files.includes(val("objective-file")) ? "picked" : "" },
                    el("td", { class: "st-name" }, el("b", {}, s.name),
                        el("div", { class: "mono st-pair", title: "measured by (situation / metric)" }, p ? `${p.situation} / ${p.metric}` : "—"),
                        el("div", { class: "hint st-hc", title: "horizon · commit (steps)" }, st ? `horizon ${st.horizon} · commit ${st.commit}` : "horizon · commit —")),
                    el("td", {}, el("span", { class: `grade ${s.grade}` }, gradeLabel(s.grade))), el("td", { class: "hint" }, s.reading), el("td", {}, use));
            })));
    }

    // choosing a strategic objective sets what it needs, and says so: human-directed (unless combined), predictive, the strategic protocol
    function useObjective(file) {
        const changes = [];
        if (!["human", "combined"].includes(mode())) { document.querySelector('input[name="mode"][value="human"]').checked = true; changes.push("methodology human-directed"); }
        const o = OPT.objectives.find((x) => x.file === file);
        if (o?.vocabulary === "strategic" && vocab() !== "strategic") {
            const strat = OPT.presets.find((p) => !p.error && p.strategic_vocabulary);
            if (strat) {
                const r = document.querySelector(`input[name="cap-type"][value="${strat.capability_kind}"]`);
                if (r && !r.checked) { r.checked = true; changes.push(`capability type ${strat.capability_kind}`); }
                fillPresets(strat.file);
                changes.push(`protocol ${strat.file.replace(/^configs\//, "")}`);
            }
        }
        fillInputs();
        $("objective-file").value = file;
        showMode();
        scheduleValidate();
        toast(changes.length ? `Objective set; also changed: ${changes.join(", ")}` : "Objective set");
    }

    function showSummary() {
        const m = modeInfo(), p = preset();
        const obj = mode() === "catalogue" ? `catalogue ${val("objective-catalogue").replace(/^configs\/objectives\//, "")}` : ["human", "combined"].includes(mode())
            ? `objective ${OPT.objectives.find((o) => o.file === val("objective-file"))?.name || (val("o-name") || "(your own)")}` : "objective chosen by the curriculum";
        $("disc-summary").textContent = [m?.label, `${capType()} capability`, p?.protocol?.label, obj, `knowledge ${val("knowledge")}`,
            mode() === "failure" && val("evidence") ? `evidence ${val("evidence").split("/").pop()}` : null, `library ${val("library")}`].filter(Boolean).join(" · ");
    }

    const NEXT = { failure: "Next: choose the failure evidence (Failure evidence).", knowledge: "Next: choose the research findings (Knowledge bundle).",
                   human: "Next: choose or describe the objective (Strategic objective).", combined: "Next: the objective (Strategic objective) and the research (Knowledge bundle).",
                   catalogue: "Next: choose the catalogue (Strategic objective)." };
    // the short summary under the cards: who sets the objective and what the agents get beyond the knowledge bundle (the full lists are in Methodology details)
    const MODE_SHORT = { autonomous: "The curriculum agent chooses the objective; the agents get the knowledge bundle only.",
                         failure: "The curriculum agent chooses from a trained PPO policy's measured failures (evidence file).",
                         knowledge: "The curriculum agent chooses the objective, guided by a research-findings file.",
                         human: "You fix the objective; the curriculum agent is skipped.",
                         catalogue: "The run pursues a catalogue's human objective statements in file order.",
                         combined: "You fix the objective; human gameplay research reaches the agents." };

    function showMode() {
        const m = modeInfo();
        $("mode-help").textContent = m ? MODE_SHORT[mode()] || m.help : "";      // one sentence; the full description and the next step are in Methodology details
        showAgents();
        showProtocol();
        showCatalogue();
        showObjective();
        showStrategies();
        showEvidence();
        showResearch();
        showSummary();
        document.querySelectorAll(".mode-block").forEach((b) => { b.hidden = !b.dataset.mode.split(" ").includes(mode()); });
        const c = OPT.capability_types.find((x) => x.key === capType());
        const p = preset();
        $("cap-help").textContent = (c ? c.help : "") + (p ? ` Configuration: ${p.description} Acceptance: ${p.acceptance}.` : "");
        $("objective-form").hidden = val("objective-file") !== "";
        $("research-note").textContent = mode() === "combined" ? "optional with a research bundle (K3R, KP3R); required otherwise" : "JSON given to the curriculum agent (run --research)";
        $("protocol-wrap").hidden = capType() !== "reactive";
        $("objectives-wrap").hidden = !m?.several_objectives;
        $("search-help").textContent = OPT.search_help[val("search")] || "";
        $("backend-help").textContent = OPT.backend_help[val("backend")] || "";
        fillKnowledge();
        const indep = val("search") === "independent";
        document.querySelectorAll(".search-independent").forEach((n) => { n.hidden = !indep; });
        document.querySelectorAll(".search-refine").forEach((n) => { n.hidden = indep; });
        $("opt-budget-wrap").hidden = !(indep && $("optimize_parameters").checked);
        // budget fields the backend would ignore for this approach are not shown
        $("objective-retries-wrap").hidden = !(OPT.curriculum_modes || []).includes(mode());
        $("explore-wrap").hidden = mode() !== "failure";
        const supported = budgetSupported();
        document.querySelectorAll(".budget-new").forEach((n) => { if (!supported) n.hidden = true; });
        $("budget-stale").hidden = supported;
        $("budget-stale").textContent = supported ? "" : "The running Lab server predates the search-budget presets and the extra budget fields: only the candidate, "
            + "evaluation, revision, proposal and optimisation budgets reach the backend until the Lab is restarted.";
    }

    function fillMetrics() {
        const sit = val("o-situation"), t = tables();
        const ok = Object.keys(t.metrics).filter((m) => (t.compatible[m] || []).includes(sit));
        options($("o-metric"), ok.map((m) => [m, m]));
        const p = preset()?.defaults || {};
        $("o-help").textContent = `${vocab()} vocabulary. ${sit}: ${text(t.situations[sit])}. ${val("o-metric")}: ${text(t.metrics[val("o-metric")])}. ` +
            `Thresholds below the floors (effect ${p.min_effect_floor}, coverage ${p.min_coverage_floor}) are raised to them.`;
    }

    function fillModels() {
        const llm = OPT.llm;
        const names = llm?.models || [];
        const configured = OPT.presets.map((p) => p.defaults?.model).filter(Boolean);
        const items = names.map((n) => [n, n]);
        for (const m of new Set(configured)) if (!names.includes(m)) items.push([m, `${m} (configured, not installed)`]);
        if (!items.length) items.push(["", llm?.available ? "no models installed (ollama pull <model>)" : "no models: Ollama is not reachable"]);
        options($("model"), items, $("model").value || preset()?.defaults.model);
        $("llm-status").textContent = !llm ? "" : llm.available ? `Ollama at ${llm.endpoint}: ${names.length} installed` : `Ollama at ${llm.endpoint} not reachable`;
        $("llm-status").title = llm?.error || "";
    }

    function fillObjectives() {
        const fits = OPT.objectives.filter((o) => !preset() || o.vocabulary === vocab());          // objectives this configuration can pursue
        const cats = [...new Set(fits.map((o) => o.catalogue))];
        const sel = $("objective-file"), keep = sel.value;
        sel.replaceChildren(el("option", { value: "" }, "define an objective here"),
            ...cats.map((c) => el("optgroup", { label: `catalogue: ${c}` },
                fits.filter((o) => o.catalogue === c).map((o) => el("option", { value: o.file, title: o.description || "" }, `${o.name || o.file} · ${o.situation}/${o.metric}`)))));
        if ([...sel.options].some((o) => o.value === keep)) sel.value = keep;
    }

    function fillInputs() {
        options($("evidence"), OPT.evidence.length ? OPT.evidence.map((e) => [e.file, `${e.file}${e.primary ? " · " + e.primary : ""}${e.games ? " · " + e.games + " games" : ""}`])
            : [["", "no evidence files yet: generate one in the Model Library (Analyze weaknesses)"]]);
        options($("research"), [...(mode() === "combined" ? [["", "none (the research bundle carries the research)"]] : []), ...(OPT.research.length ? OPT.research.map((f) => [f, f]) : [["", "no research files (configs/research*.json)"]])]);
        options($("protocol-file"), [["", "none"], ...(OPT.protocol_files || []).map((f) => [f, f])]);
        fillObjectives();
    }

    function buildForm() {
        $("config-file").textContent = "";
        choiceCards($("cap-type"), "cap-type", OPT.capability_types, "reactive");
        choiceCards($("mode"), "mode", OPT.modes, "autonomous");
        options($("o-situation"), Object.keys(OPT.situations).map((s) => [s, s]), "danger_near");
        fillInputs();
        fillModels();
        fillPresets();
        showMode();
        $("disc-form").addEventListener("input", (ev) => {
            const id = ev.target.id || "";
            if (ev.target.name === "cap-type") fillPresets();
            if (id === "preset") applyPreset();
            if (ev.target.name === "mode") { const keep = val("research"); fillInputs(); if ([...$("research").options].some((o) => o.value === keep)) $("research").value = keep; }
            if (id === "o-situation" || id === "o-metric") fillMetrics();
            if (id === "budget-preset") applyBudgetPreset();
            else if (id === "search" && budgetSupported() && val("budget-preset") !== "custom") applyBudgetPreset();   // same preset, the other search's fields
            else if (budgetKeys().has(id) || id === "search") syncBudgetPreset();
            showMode();
            scheduleValidate();
        });
        $("validate").addEventListener("click", validate);
        $("copy-command").addEventListener("click", () => lastPlan?.command && copyText(lastPlan.command));
        $("add-queue").addEventListener("click", addToQueue);
        // failure evidence is generated in the Model Library (Analyze weaknesses, library.js); the manifest snapshot and human-reference tools are
        // in the Skill Library (Library actions, a library's Management tab; libraries.js)
        $("pause").addEventListener("change", async () => { await api("discovery/pause", { paused: $("pause").checked }); refreshState(); });
    }

    let vTimer = null;
    function scheduleValidate() { clearTimeout(vTimer); vTimer = setTimeout(validate, 350); }

    async function validate() {
        const seq = ++validateSeq;
        let plan;
        try { plan = await api("discovery/validate", spec()); }
        catch (e) { plan = { ok: false, errors: [e.message], warnings: [] }; }
        if (seq !== validateSeq) return;
        lastPlan = plan;
        const box = $("validation");
        box.replaceChildren();
        document.querySelectorAll("#disc-form .has-error").forEach((n) => n.classList.remove("has-error"));
        if (plan.errors?.length) box.append(el("div", { class: "msg bad" }, el("ul", {}, plan.errors.map(errorItem))));
        $("disc-status").textContent = plan.errors?.length ? `${plan.errors.length} problem(s); each links to its setting` : plan.ok ? "Valid" : "";
        if (plan.warnings?.length) box.append(el("div", { class: "msg warn" }, el("ul", {}, plan.warnings.map((e) => el("li", {}, e)))));
        if (plan.ok) box.append(el("div", { class: "msg ok" }, `Valid: skillforge.discovery accepted these settings (${plan.capability_kind}, ${plan.config}).` +
            (plan.objective_to_write ? ` The objective is written to runs/_lab/objectives/${plan.objective_to_write.name}.json when you queue the run.` : "")));
        $("command").querySelector("span").textContent = plan.command || "";
        renderBudget(plan);
        $("add-queue").disabled = !plan.ok;
    }

    // the setting a validation message is about (lab/discovery.py build() names it), to mark it and jump to its tab
    const ERROR_FIELDS = [[/llm\.model|LLM model|model name/, "model"],
        // budgets (lab/discovery.py BUDGET_FIELDS labels); before the generic objective, evidence and optimisation patterns below
        [/duplicate retries/, "duplicate_retries"], [/programmer call cap/, "max_programmer_calls"], [/format retries/, "format_retries"],
        [/objective retries/, "objective_retries"], [/critic review of accepted/, "critic_reviews_accepted"], [/critic reviews/, "critic_mode"],
        [/per-candidate optimisation limit/, "optimizer_max_evaluations"], [/optimisation grid/, "optimizer_grid"], [/ranked weaknesses/, "explore_top_k"],
        [/reply token limit/, "max_tokens"], [/context length/, "num_ctx"],
        [/candidate budget/, "sampling_budget"], [/evaluation budget/, "shortlist"],
        [/revision rounds/, "max_revisions"], [/proposals per round/, "proposals_per_revision"], [/optimisation budget/, "optimizer_total_evaluations"],
        [/parameter optimisation/, "optimize_parameters"], [/runtime repair/, "runtime_repair"], [/objectives per run/, "max_objectives"],
        [/knowledge bundle|discovery\.knowledge/, "knowledge"], [/frozen protocol|--protocol|protocol file/, "protocol-file"],
        [/objective catalogue|catalogue/, "objective-catalogue"], [/evidence/, "evidence"], [/research/, "research"],
        [/^objective: name|objective: .*name/, "o-name"], [/^objective: .*situation/, "o-situation"], [/^objective: .*metric/, "o-metric"],
        [/^objective: .*description/, "o-description"], [/^objective: .*weakness/, "o-weakness"], [/^objective: .*min_effect/, "o-effect"],
        [/^objective: .*min_coverage/, "o-coverage"], [/objective/, "objective-file"], [/library/, "library"], [/configuration|ConfigError in/, "preset"]];

    function errorItem(msg) {
        const hit = ERROR_FIELDS.find(([re]) => re.test(msg));
        const f = hit ? $(hit[1]) : null;
        if (!f) return el("li", {}, msg);
        f.classList.add("has-error");
        f.closest(".field, label")?.classList.add("has-error");
        const label = f.closest(".exp-sec[data-section]")?.dataset.section || "";        // the section that holds the setting
        return el("li", {}, msg, el("button", { class: "link goto", type: "button", onclick: () => window.SFShell?.reveal(f) }, `Go to the setting${label ? ` (${label})` : ""}`));
    }

    async function addToQueue() {
        $("add-queue").disabled = true;
        try { const job = await api("discovery/queue", spec()); toast(`Queued ${job.name}`); }
        catch (e) { toast(e.message); }
        await refreshState();
        validate();
    }

    // ---- failure evidence from the Model Library ----------------------------------------------------------------------
    // Evidence is generated in the Model Library (Analyze weaknesses). Its "Open in Discovery" links here with ?evidence=<file>, which selects the
    // failure-driven methodology and that file. Older links (?policy=<run>, "Find weaknesses") now open that model's analysis in the Model Library.

    function useEvidenceLink() {
        const q = new URLSearchParams(location.search);
        const policy = q.get("policy"), file = q.get("evidence");
        if (policy && !file) { location.replace(`/library.html?id=${encodeURIComponent("local:" + policy)}&analyze=1`); return; }
        if (!file) return;
        history.replaceState(null, "", location.pathname);
        if (!OPT.evidence.some((e) => e.file === file)) { toast(`${file} is not among the evidence files the Lab lists`); return; }
        const r = document.querySelector('input[name="mode"][value="failure"]');
        if (r) r.checked = true;
        fillInputs();
        $("evidence").value = file;
        showMode();
        $("sec-evidence")?.scrollIntoView({ behavior: "smooth", block: "start" });
        scheduleValidate();
    }

    // ---- queue and progress ---------------------------------------------------------------------------------------------

    function stat(k, v) { return el("div", { class: "stat" }, el("div", { class: "k" }, k), el("div", { class: "v" }, v)); }

    function progressBlock(p) {
        if (!p) return el("div", { class: "hint" }, "Waiting for the run directory…");
        const c = p.counts;
        const obj = p.objectives[p.objectives.length - 1];
        return el("div", {},
            el("div", { class: "stats" }, stat("Stage", p.stage_label), stat("Elapsed", fmt.dur(p.elapsed)),
               stat("Evaluated", fmt.int(c.evaluated)), stat("Accepted", fmt.int(c.accepted)), stat("Rejected", fmt.int(c.rejected))),
            obj ? el("div", { class: "hint", style: "margin-top:6px" }, `Objective (${obj.source || "curriculum"}): ${obj.name} · ${obj.situation}/${obj.metric} · ${obj.description || ""}`) : null,
            el("div", { class: "hint" }, `Duplicates: ${c.code_duplicates} code, ${c.behaviour_duplicates} behaviour · unreadable replies ${c.unreadable} · shortlisted ${c.shortlisted} · optimised ${c.optimised}`));
    }

    async function act(job, action) {
        try { await api(`jobs/${job.id}/${action}`, {}); } catch (e) { toast(e.message); }
        refreshState();
    }

    function queuedText(job, st) {
        if (st.discovery_paused) return "queued (paused)";
        const h = st.heavy?.running;
        return h && st.heavy.exclusive && h.id !== job.id ? `queued (waits for ${h.kind} ${h.name})` : "queued";
    }

    function jobNode(job, st) {
        const actions = [];
        if (job.status === "queued") actions.push(el("button", { class: "small", title: "move up", onclick: () => act(job, "up") }, "↑"),
            el("button", { class: "small", title: "move down", onclick: () => act(job, "down") }, "↓"),
            el("button", { class: "small danger", onclick: () => act(job, "remove") }, "Remove"));
        else if (job.status === "running") { const b = el("button", { class: "small danger" }, "Cancel"); armedClick(b, () => act(job, "stop")); actions.push(b); }
        else {
            if (job.run_dir) actions.push(el("button", { class: "small", onclick: () => showRun(job.run_dir) }, "Results"));
            actions.push(el("button", { class: "small", onclick: () => { if (openLogs.has(job.id)) openLogs.delete(job.id); else openLogs.add(job.id); refreshState(); } },
                openLogs.has(job.id) ? "Hide output" : "Output"), el("button", { class: "small", onclick: () => act(job, "remove") }, "Dismiss"));
        }
        actions.unshift(terminalButton({ job: job.id }));
        const i = job.info || {};
        const meta = job.kind === "discovery" ? `${i.capability_kind || "reactive"} · ${i.mode} · ${(i.sets || []).length} setting(s)` : `${TOOL_LABEL[job.kind]} → ${i.out}`;
        const node = el("div", { class: `job ${job.status}` },
            el("div", { class: "head" }, el("span", { class: `badge ${job.status}` }, job.status === "queued" ? queuedText(job, st) : job.status),
               el("span", { class: "name" }, job.name), el("span", { class: "meta" }, meta + (job.exit_code !== null && job.exit_code !== undefined ? ` · exit code ${job.exit_code}` : "")),
               el("div", { class: "actions" }, actions)),
            el("div", { class: "cmdline" }, job.command),
            job.error ? el("div", { class: "err" }, job.error) : null,
            job.kind === "discovery" && job.status !== "queued" ? progressBlock(job.progress) : null,
            job.kind !== "discovery" && job.status === "done" ? el("div", { class: "hint" }, `Written ${i.written || i.out}.`) : null);
        if (job.status === "running") node.append(el("pre", { class: "log", style: "max-height:160px" }, (job.log_tail || []).slice(-12).join("\n")));
        else if (openLogs.has(job.id)) {
            const pre = el("pre", { class: "log" }, "loading…");
            node.append(pre);
            api(`jobs/${job.id}/log`).then(({ lines }) => { pre.textContent = lines.join("\n") + (job.log_file ? `\n\n(full log: ${job.log_file})` : ""); }).catch(() => {});
        }
        return node;
    }

    let lastSig = null, finishedSeen = null;
    async function refreshState() {
        let st;
        try { st = await api("state"); $("server-status").textContent = ""; }
        catch { $("server-status").textContent = "server not reachable"; window.SFShell?.stateError(); return; }
        window.SFShell?.state(st);
        $("pause").checked = st.discovery_paused;
        const jobs = st.discovery_jobs;
        const sig = JSON.stringify([jobs, [...openLogs], st.heavy, st.discovery_paused]);
        if (sig !== lastSig) {
            lastSig = sig;
            $("queue").replaceChildren(...(jobs.length ? [...jobs].reverse().map((j) => jobNode(j, st))
                : [el("div", { class: "empty" }, "No discovery jobs queued. Configure a run and press Add to queue.")]));
        }
        const finished = jobs.filter((j) => j.finished).length;
        if (finished !== finishedSeen) {
            if (finishedSeen !== null) reloadOptions();
            finishedSeen = finished;
            loadRuns();
        }
        const running = jobs.find((j) => j.status === "running" && j.run_dir);
        if (running && detailDir === running.run_dir) showRun(detailDir, true);
    }

    async function reloadOptions() {
        try {
            const o = await api("discovery/options?models=0");
            OPT = { ...OPT, evidence: o.evidence, objectives: o.objectives, research: o.research };
        } catch { return; }
        fillInputs();
    }

    // ---- recorded runs ------------------------------------------------------------------------------------------------

    // workspace management of the run list (workspace.js): selection, protection, archive / delete previews
    let manageRuns = false, RUN_INV = null, lastRuns = [], runView = {}, focusApplied = null;
    const pickedRuns = new Set();
    const runFocus = { showAll: false };

    function visibleRuns() {
        return lastRuns.filter((r) => (!r.hidden || $("runs-hidden").checked) && (!runView.focus || runFocus.showAll || r.library === runView.focus));
    }

    async function loadRunInventory() {
        $("runs-usage").textContent = "checking dependencies…";
        try {
            const inv = await api("workspace/inventory");
            RUN_INV = Object.fromEntries(inv.runs.map((r) => [r.run_id, r]));
            const t = inv.totals;
            $("runs-usage").textContent = `${t.protected_runs} of ${t.runs} runs protected · ${WS.size(t.discovery_bytes)} · archived ${t.archived_items} item(s)`;
        } catch (e) { RUN_INV = null; $("runs-usage").textContent = `inventory failed: ${e.message}`; }
        renderRuns();
    }

    function renderRunsBar() {
        const ids = [...pickedRuns];
        $("runs-selected").textContent = `${ids.length} selected`;
        $("runs-archive").disabled = $("runs-delete").disabled = !ids.length;
        $("runs-hide").disabled = !lastRuns.some((r) => pickedRuns.has(r.id) && !r.hidden);
        $("runs-unhide").disabled = !lastRuns.some((r) => pickedRuns.has(r.id) && r.hidden);
    }

    async function hideRuns(unhide) {
        const ids = [...pickedRuns];
        try { if (unhide) await WS.unhide(ids); else await WS.hide(ids); toast(`${unhide ? "Unhid" : "Hid"} ${ids.length} run(s); their files are untouched`); }
        catch (e) { toast(e.message); }
        await runsChanged();
    }

    async function runsChanged() {
        pickedRuns.clear();
        RUN_INV = null;
        await loadRuns();
        if (manageRuns) await loadRunInventory();
    }

    function renderRuns() {
        const runs = visibleRuns();
        const hiddenN = lastRuns.filter((r) => r.hidden).length;
        $("runs-count").textContent = `${runs.length} shown${lastRuns.length !== runs.length ? ` of ${lastRuns.length}` : ""}${hiddenN ? ` · ${hiddenN} hidden` : ""}${$("runs-all").checked ? "" : " (newest)"}`;
        WS.focusBanner($("runs-focus"), runView, runFocus, { what: "runs", onToggle: renderRuns, onChange: runsChanged });
        for (const c of $("runs").querySelectorAll(".ws-col")) c.hidden = !manageRuns;
        const body = $("runs").querySelector("tbody");
        body.replaceChildren(...(runs.length ? runs.map((r) => {
            const w = manageRuns && RUN_INV ? RUN_INV[r.run_id] : null;
            const cb = el("input", { type: "checkbox", class: "ws-pick", checked: pickedRuns.has(r.id), "aria-label": `select run ${r.run_id}` });
            cb.addEventListener("click", (ev) => ev.stopPropagation());
            cb.addEventListener("change", () => { cb.checked ? pickedRuns.add(r.id) : pickedRuns.delete(r.id); renderRunsBar(); });
            return el("tr", { class: r.dir === detailDir ? "sel" : "", onclick: () => showRun(r.dir), title: r.dir, "data-run": r.run_id },
                manageRuns ? el("td", {}, cb) : null,
                el("td", { class: "mono" }, r.run_id, r.hidden ? el("span", { class: "badge stopped", title: "hidden from the active workspace; files untouched" }, " hidden") : null),
                el("td", { class: "cut", title: [r.methodology_label || r.objective_source, r.input_class ? `input class ${r.input_class}` : ""].filter(Boolean).join(" · ") }, r.methodology_label || r.objective_source || "—"),
                el("td", { class: "cut", title: `${r.capability_kind} · ${r.protocol_label || "—"}` }, `${r.capability_kind} · ${r.protocol_label || "—"}`, r.reference_policies?.length ? el("div", { class: "hint" }, `vs ${r.reference_policies.map((x) => x.split(" ")[0]).join(", ")}`) : null),
                el("td", { class: "cut", title: (r.objectives || []).join(", ") }, (r.objectives || []).join(", ") || "—"),
                el("td", { class: "cut", title: r.status }, r.status, r.candidates !== null && r.candidates !== undefined
                    ? el("div", { class: "hint" }, `${fmt.int(r.candidates)} candidates · ${fmt.int(r.invalid)} unreadable · ${fmt.int(r.accepted)} accepted`) : null),
                el("td", { class: "cut", title: r.model || "" }, r.model || "—"), el("td", { class: "cut", title: `${r.knowledge || ""} · ${r.search || ""}` }, r.knowledge || "—", el("div", { class: "hint" }, r.search || "")),
                manageRuns ? el("td", { class: "num" }, w ? WS.size(w.bytes) : "—") : null,
                manageRuns ? el("td", {}, w ? (w.protected ? el("span", { class: "badge protected", title: w.reasons.slice(0, 6).map(WS.reasonText).join("\n") }, w.reasons[0].label) : el("span", { class: "hint" }, "not protected")) : "…") : null);
        }) : [el("tr", {}, el("td", { colspan: 10, class: "empty" }, "No discovery runs recorded under runs/ yet."))]));
        renderRunsBar();
    }

    async function loadRuns() {
        let runs = [];
        let d;
        try { d = await api(`discovery/runs${$("runs-all").checked ? "?limit=all" : ""}`); runs = d.runs; } catch { return; }
        lastRuns = runs;
        runView = d.workspace_view || {};
        if (runView.focus && focusApplied !== runView.focus && runView.focus_path) {       // a focused workspace: new runs go into its library
            focusApplied = runView.focus;
            $("library").value = runView.focus_path;
            $("library").dispatchEvent(new Event("input", { bubbles: true }));
        }
        renderRuns();
    }

    function setupRunManagement() {
        $("runs-all").addEventListener("change", loadRuns);
        $("runs-manage").addEventListener("click", () => {
            manageRuns = !manageRuns;
            $("runs-manage-bar").hidden = !manageRuns;
            $("runs-manage").textContent = manageRuns ? "Done" : "Manage…";
            if (manageRuns && !RUN_INV) loadRunInventory(); else renderRuns();
        });
        $("runs-select-shown").addEventListener("click", () => { for (const r of visibleRuns()) { const w = RUN_INV?.[r.run_id]; if (w && !w.protected) pickedRuns.add(r.id); } renderRuns(); });
        $("runs-select-none").addEventListener("click", () => { pickedRuns.clear(); renderRuns(); });
        $("runs-select-every").addEventListener("click", () => { for (const r of visibleRuns()) pickedRuns.add(r.id); renderRuns(); });
        $("runs-hidden").addEventListener("change", renderRuns);
        $("runs-hide").addEventListener("click", () => hideRuns(false));
        $("runs-unhide").addEventListener("click", () => hideRuns(true));
        $("runs-archive").addEventListener("click", () => WS.preview("archive", { ids: [...pickedRuns] }, { onDone: runsChanged }));
        $("runs-delete").addEventListener("click", () => WS.preview("delete", { ids: [...pickedRuns] }, { onDone: runsChanged }));
        $("clear-finished").addEventListener("click", async () => {
            try { const r = await api("clear", { queues: ["discovery"] }); toast(`Cleared ${r.removed} finished discovery job(s); their runs and results stay`); } catch (e) { toast(e.message); }
            openLogs.clear();
            refreshState();
        });
        WS.freshLibraryForm($("fresh-lib"), {
            hint: "Creates a new, empty library under runs/ and sets it as this run's target library: the curriculum starts without the old library's attempts and capabilities. Existing libraries stay as they are.",
            onCreated: (r) => { $("library").value = r.library; $("library").dispatchEvent(new Event("input", { bubbles: true })); focusApplied = r.focused ? r.runs_relative : focusApplied; runsChanged(); },
        });
    }

    function predictiveTable(rows) {
        if (!rows?.length) return null;
        const v = (x) => (x === null || x === undefined ? "not recorded" : x);
        return el("details", { class: "advanced", open: true }, el("summary", {}, `Predictive development evaluation (${rows.length} candidate${rows.length > 1 ? "s" : ""})`),
            el("div", { class: "hint" }, "Branched advice: where the capability acts and differs from the pathfinding controller, both first moves are simulated from the same snapshot. Diagnostic only."),
            el("table", { class: "data compact" },
                el("thead", {}, el("tr", {}, ["candidate", "status", "branched", "benefit", "harm", "neutral", "life-loss Δ", "pellets Δ", "failed requirements"].map((h) => el("th", {}, h)))),
                el("tbody", {}, rows.map((r) => el("tr", {}, el("td", { class: "mono" }, r.candidate), el("td", {}, r.status),
                    ...(r.advice ? [r.advice.branched, r.advice.benefit, r.advice.harm, r.advice.neutral, r.advice.life_lost_delta, r.advice.pellets_delta].map((x) => el("td", { class: "num" }, String(v(x))))
                        : [el("td", { colspan: 6, class: "hint" }, "not run (an earlier stage failed)")]),
                    el("td", {}, r.failed.join(", ")))))));
    }

    // every candidate of the run: outcome, the stage it reached, why it failed, and a link to its source, evaluation and refinement history
    function candidatesTable(p) {
        const rows = p.candidates || [];
        if (!rows.length) return null;
        const reasonText = (c) => c.duplicate_of ? `duplicate of ${c.duplicate_of}` : c.failed.length ? c.failed.join(", ") : c.outcome === "accepted" ? "all requirements met" : "";
        // the failure category (format, static, runtime, legality, cost, behaviour, parameters, duplicate), then its evidence: the first static error or
        // runtime error with its count, and how many targeted repairs the reply used (records written before these fields show the requirements only)
        const reason = (c) => {
            const detail = c.static_errors?.length ? c.static_errors[0] : c.runtime_errors?.length ? `${c.runtime_errors[0].error} (×${c.runtime_errors[0].count})`
                : (c.problems || [])[0] || "";
            return [c.failure_category ? el("span", { class: "tag" }, c.failure_category) : null, " ", reasonText(c),
                detail ? el("div", { class: "mono", style: "font-size:11px;white-space:normal" }, detail.length > 220 ? detail.slice(0, 217) + "…" : detail) : null,
                c.repair_attempts ? el("div", {}, `${c.repair_attempts} repair attempt(s)`) : null,
                c.normalized ? el("div", {}, "normalized (none_guard)") : null,
                c.tie_policy === "abstain" || c.tie_policy === "abstain_v2" ? el("div", {}, `tie policy: ${c.tie_policy}`) : null];
        };
        const filterBox = el("select", { "aria-label": "candidate filter" }, ...[["all", "all"], ["rejected", "rejected"], ["accepted", "accepted"], ["runtime", "runtime problems"], ["duplicate", "duplicates"]]
            .map(([v, l]) => el("option", { value: v }, l)));
        const body = el("tbody");
        const draw = () => {
            const f = filterBox.value;
            body.replaceChildren(...rows.filter((c) => f === "all" || (f === "runtime" ? c.runtime_problem : f === "duplicate" ? /duplicate/.test(c.outcome || "") : c.outcome === f))
                .map((c) => el("tr", { class: c.runtime_problem ? "warn" : "" }, el("td", { class: "mono" }, c.candidate),
                    el("td", {}, c.outcome || "—"), el("td", {}, c.last_stage || "—"),
                    el("td", { class: "num" }, c.requirements[1] ? `${c.requirements[0]}/${c.requirements[1]}` : "—"),
                    el("td", { class: "hint", style: "max-width:320px" }, reason(c)),
                    el("td", {}, c.revision ? `rev ${c.revision}${c.base ? " of " + c.base : ""}` : c.proposal !== null && c.proposal !== undefined ? `proposal ${c.proposal}` : ""),
                    el("td", {}, c.has_source || c.has_evaluation ? el("a", { class: "btn small", href: `/skills.html?id=${encodeURIComponent(c.entry_id)}${c.outcome === "accepted" && c.skill_id ? `&q=${encodeURIComponent(c.skill_id)}` : ""}`,
                        title: "source code, evaluation measurements, rejection reasons, discovery and refinement history" }, "Inspect") : "",
                        terminalButton({ run: p.dir, candidate: c.candidate, stream: "all" }, "Terminal")))));
        };
        filterBox.addEventListener("change", draw);
        draw();
        return el("details", { class: "advanced", open: !p.accepted.length },
            el("summary", {}, `Candidates (${rows.length}: ${rows.filter((c) => c.outcome === "accepted").length} accepted, ${rows.filter((c) => c.runtime_problem).length} with runtime problems)`),
            el("div", { class: "actions", style: "margin:6px 0" }, el("span", { class: "hint" }, "Show"), filterBox,
                el("span", { class: "hint" }, "Inspect opens the candidate in the Skill Library: source, evaluation stages and measurements, failed requirements, critic and refinement history.")),
            el("div", { class: "table-wrap", style: "max-height:360px;overflow:auto" }, el("table", { class: "data compact" },
                el("thead", {}, el("tr", {}, ["candidate", "outcome", "last stage", "dev reqs", "why", "lineage", ""].map((h) => el("th", {}, h)))), body)));
    }

    function costTable(c) {
        if (!c || !Object.keys(c).length) return null;
        return el("details", { class: "advanced" }, el("summary", {}, "Generation cost by agent (llm_calls.json)"),
            el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, ["agent", "calls", "failed", "seconds", "prompt tokens", "reply tokens"].map((h) => el("th", {}, h)))),
                el("tbody", {}, Object.entries(c).map(([role, r]) => el("tr", {}, el("td", {}, role), ...[r.calls, r.failed, r.seconds, r.prompt_tokens, r.reply_tokens].map((x) => el("td", { class: "num" }, fmt.int(x))))))),
            el("div", { class: "hint" }, "Local models: no monetary cost. Evaluation time is in the summary above."));
    }

    async function showRun(dir, quiet) {
        detailDir = dir;
        const box = $("run-detail");
        let p;
        try { p = await api(`discovery/run?dir=${encodeURIComponent(dir)}`); }
        catch (e) { if (!quiet) toast(e.message); return; }
        const s = p.settings, m = p.metrics || {};
        const rows = [["Methodology", s.methodology_label && `${s.methodology_label}${s.input_class ? ` (input class ${s.input_class})` : ""}`],
                      ["Capability type", s.capability_kind], ["Evaluation protocol", s.protocol_label], ["Reference policies", (s.reference_policies || []).join("; ")],
                      ["Model", s.model], ["Knowledge", s.knowledge], ["Research inputs", s.research_inputs ? `findings file${s.knowledge_sources?.length ? "; sources " + s.knowledge_sources.join(", ") : ""}` : (s.knowledge_sources?.length ? s.knowledge_sources.join(", ") : null)],
                      ["Search", s.search], ["Objective source", s.objective_source],
                      ["Evidence", s.evidence], ["Acceptance mode", s.acceptance_mode], ["Origin", s.origin], ["Started", s.started], ["Author", s.author]].filter(([, x]) => x);
        box.hidden = false;
        fill(box,
            el("h2", {}, `Run ${p.run_id}`, el("span", { class: "right" }, el("button", { class: "small", onclick: () => { box.hidden = true; detailDir = null; loadRuns(); } }, "Close"))),
            el("div", { class: "actions", style: "margin-bottom:8px" }, el("span", { class: "hint mono" }, p.dir),
                terminalButton({ run: p.dir, stream: "discovery" }), terminalButton({ run: p.dir, stream: "llm" }, "LLM calls in Terminal"),
                el("a", { class: "btn small", href: `/api/skills/run-export?run=${encodeURIComponent(p.dir)}`, title: "records, events, results and candidates; repository-relative paths" }, "Export run (.zip)"),
                el("a", { class: "btn small", href: `/api/skills/run-export?run=${encodeURIComponent(p.dir)}&llm=1`, title: "also every prompt and reply (llm_calls.json; large)" }, "Export with LLM calls")),
            p.imported ? el("div", { class: "msg info" }, "Imported discovery run: the exporter's records, shown for inspection. No candidate was executed, accepted or registered here.") : null,
            p.finished ? el("div", { class: `msg ${p.accepted.length ? "ok" : "warn"}` }, `Status: ${p.status}.`,
                p.accepted.length ? el("ul", {}, p.accepted.map((a) => el("li", {}, `${a.objective}: accepted as `, el("a", { href: "/skills.html", "data-skill": a.skill_id }, a.skill_id),
                    " · ", el("a", { href: "/skills.html?tab=libraries" }, "in the Skill Library")))) : null,
                p.note ? el("div", { class: "hint" }, p.note) : null)
                : el("div", { class: "msg info" }, `In progress or interrupted (no result.json yet): ${p.stage_label}.`),
            progressBlock(p),
            el("table", { class: "data compact", style: "margin-top:10px" }, el("tbody", {}, rows.map(([k, x]) => el("tr", {}, el("td", { class: "key" }, k), el("td", {}, String(x)))))),
            p.metrics ? el("div", { class: "hint", style: "margin-top:8px" },
                `Candidates ${fmt.int(m.candidates_total)} (evaluated ${fmt.int(m.candidates_evaluated)}, unreadable ${fmt.int(m.malformed_responses)}, distinct behaviours ${fmt.int(m.distinct_behaviours)}) · ` +
                `generation ${fmt.dur(m.generation_seconds)} · evaluation ${fmt.dur(m.evaluation_seconds)}`) : null,
            (p.objective_results || []).length ? el("table", { class: "data compact", style: "margin-top:10px" },
                el("thead", {}, el("tr", {}, el("th", {}, "objective"), el("th", {}, "result"), el("th", {}, "reason"))),
                el("tbody", {}, p.objective_results.map((o) => el("tr", {}, el("td", {}, o.objective || "—"), el("td", {}, o.status), el("td", {}, o.reason || ""))))) : null,
            predictiveTable(p.predictive),
            p.rejected.length ? el("details", { class: "advanced", open: !p.accepted.length && !p.predictive?.length },
                el("summary", {}, `Rejected candidates (${p.rejected.length})`),
                el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, el("th", {}, "candidate"), el("th", {}, "stage"), el("th", {}, "failed requirements"))),
                   el("tbody", {}, p.rejected.map((r) => el("tr", {}, el("td", { class: "mono" }, r.candidate), el("td", {}, r.stage || r.status), el("td", {}, r.failed.join(", "))))))) : null,
            p.malformed.length ? el("details", { class: "advanced" }, el("summary", {}, `Unreadable replies (${p.malformed.length})`),
                el("ul", {}, p.malformed.map((x) => el("li", {}, `${x.candidate}: ${x.problems.join("; ")}`)))) : null,
            candidatesTable(p),
            costTable(p.llm_calls));
        // accepted capabilities open as registered versions in the Skill Library
        for (const a of box.querySelectorAll("a[data-skill]")) a.href = `/skills.html?q=${encodeURIComponent(a.dataset.skill)}`;
        if (!quiet) { loadRuns(); box.scrollIntoView({ behavior: "smooth", block: "nearest" }); }
    }

    async function importRun(ev) {
        const file = ev.target.files[0];
        if (!file) return;
        const box = $("run-import-msg");
        box.replaceChildren(el("div", { class: "hint" }, `Importing ${file.name}…`));
        try {
            const res = await fetch("/api/skills/run-import", { method: "POST", headers: { "Content-Type": "application/zip" }, body: file });
            const d = await res.json();
            if (!res.ok) throw new Error(d.error || `HTTP ${res.status}`);
            box.replaceChildren(el("div", { class: "msg ok" }, `Imported ${d.run_id || "run"} as ${d.run} (${d.files} files).`));
            await loadRuns();
            showRun(d.run);
        } catch (e) {
            box.replaceChildren(el("div", { class: "msg bad" }, `Import refused: ${e.message}`));
        }
        ev.target.value = "";
    }

    // Reference configurations (refconfigs.js): a saved configuration joins the Evaluation protocol list; "Use in a discovery run" selects it
    async function reloadPresets() {
        try {
            const o = await api("discovery/options?models=0");
            OPT = { ...OPT, presets: o.presets, protocol_files: o.protocol_files };
            return true;
        } catch { return false; }
    }
    document.addEventListener("sf:refconfigs-changed", async () => {
        if (!OPT || !(await reloadPresets())) return;
        const keep = val("protocol-file");
        fillPresets(val("preset"));
        fillInputs();
        $("protocol-file").value = keep;
        showMode();
    });
    document.addEventListener("sf:use-config", async (ev) => {
        if (!OPT || !(await reloadPresets())) return;
        const p = OPT.presets.find((x) => x.file === ev.detail.file && !x.error);
        if (!p) { toast(`${ev.detail.file} is not in the configuration list`); return; }
        if (capType() !== p.capability_kind) document.querySelector(`input[name="cap-type"][value="${p.capability_kind}"]`)?.click();
        fillPresets(p.file);
        fillInputs();
        $("protocol-file").value = ev.detail.protocol_file && p.capability_kind === "reactive" ? ev.detail.protocol_file : "";
        showMode();                                               // redraws the protocol and prerequisites cards for the selected file
        $("sec-protocol").scrollIntoView({ behavior: "smooth", block: "start" });
        validate();
    });

    async function start() {
        $("run-import").addEventListener("change", importRun);
        try { OPT = await api("discovery/options"); }
        catch (e) { $("server-status").textContent = "server not reachable"; $("validation").append(el("div", { class: "msg bad" }, e.message)); return; }
        buildForm();
        setupRunManagement();
        useEvidenceLink();
        loadRuns();
        validate();
        refreshState();
        setInterval(refreshState, 3000);
    }

    start();
})();
