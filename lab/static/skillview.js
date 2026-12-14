// SkillForge Lab: reusable, read-only presentation components for skills and evaluations (used by skills.html and the experiment detail in library.html).
// Everything is built with el()/textContent: text from discovery artifacts and imported packages is untrusted and is never inserted as HTML.
// Nothing here executes skill source. Environment-specific words (metric names, requirement labels, helper names) arrive in the API payloads.

const STATUS_CLASS = { registered_production: "done", predictive_dev: "running", experimental: "running", human_reference: "diag",
                       registered_other: "stopped", diagnostic: "diag", accepted_unregistered: "done", screened: "running", rejected: "failed",
                       invalid: "failed", duplicate: "", imported_unverified: "stopped", unclassified: "stopped" };

function statusBadge(status, labels) {
    return el("span", { class: `badge ${STATUS_CLASS[status] ?? ""}`, title: labels?.[status]?.help || "" }, labels?.[status]?.label || status);
}

function shortHash(h, n = 12) { return h ? String(h).slice(0, n) : null; }

function valueText(v) {
    if (v === null || v === undefined) return "—";
    if (typeof v === "number") return Number.isInteger(v) ? String(v) : Number(v.toPrecision(4)).toString();
    if (typeof v === "boolean") return v ? "true" : "false";
    if (Array.isArray(v)) return v.length ? v.map(valueText).join(", ") : "—";
    if (typeof v === "object") {
        const entries = Object.entries(v);
        return entries.length ? entries.map(([k, x]) => `${k}: ${valueText(x)}`).join(", ") : "—";
    }
    return String(v);
}

function kvTable(rows) {
    return el("div", { class: "kv" }, rows.flatMap(([k, v, hint]) => [el("div", { title: hint || "" }, k),
        el("div", {}, v === null || v === undefined || v === ""
            ? el("span", { class: "na" }, "not recorded")
            : (v instanceof Node || Array.isArray(v) && v.some((x) => x instanceof Node)) ? v
            : typeof v === "object" ? valueText(v) : v)]));
}

function sectionBox(title, ...body) { return el("div", { class: "detail-section" }, el("h3", { class: "sub-head" }, title), ...body); }

// ---- source viewer: read-only, highlighted by a small tokenizer, with copy and download ------------------------------------------------------------------

const PY_KEYWORDS = new Set([
    "and", "as", "assert", "break", "class", "continue", "def", "del", "elif", "else",
    "except", "False", "finally", "for", "from", "global", "if", "import", "in", "is",
    "lambda", "None", "nonlocal", "not", "or", "pass", "raise", "return", "True",
    "try", "while", "with", "yield",
]);
const PY_BUILTINS = new Set([
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len", "list",
    "max", "min", "range", "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip",
]);
const PY_TOKEN = /(#[^\n]*)|("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|(\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)|([A-Za-z_][A-Za-z0-9_]*)/g;

function highlightPythonLines(text, helpers) {
    const src = String(text).replace(/\r\n/g, "\n");
    const rows = [[]];
    const pushPiece = (piece, cls) => {
        const parts = piece.split("\n");
        for (let i = 0; i < parts.length; i++) {
            if (i > 0) rows.push([]);
            if (parts[i]) rows[rows.length - 1].push(cls ? el("span", { class: cls }, parts[i]) : parts[i]);
        }
    };
    let last = 0, m;
    PY_TOKEN.lastIndex = 0;
    while ((m = PY_TOKEN.exec(src))) {
        if (m.index > last) pushPiece(src.slice(last, m.index), null);
        const [tok, com, str, num, id] = m;
        let cls = null;
        if (com) cls = "tk-com";
        else if (str) cls = "tk-str";
        else if (num) cls = "tk-num";
        else if (PY_KEYWORDS.has(id)) cls = "tk-kw";
        else if (id.startsWith("PARAM_")) cls = "tk-param";
        else if (helpers.has(id)) cls = "tk-helper";
        else if (PY_BUILTINS.has(id)) cls = "tk-builtin";
        pushPiece(tok, cls);
        last = m.index + tok.length;
    }
    if (last < src.length) pushPiece(src.slice(last), null);
    return rows;
}

function sourceViewer(text, opts = {}) {
    const helpers = new Set(opts.helpers || []);
    const rows = highlightPythonLines(text, helpers);
    const code = el("div", { class: "src-code", role: "region", "aria-label": opts.ariaLabel || "skill source (read only)", tabindex: 0 },
        rows.map((cells, i) => el("div", { class: "src-line" }, el("span", { class: "src-no" }, String(i + 1)), el("span", { class: "src-text" }, cells))));
    const bar = el("div", { class: "actions src-bar" },
        el("button", { class: "small", type: "button", onclick: () => copyText(text) }, "Copy"),
        opts.downloadUrl ? el("a", { class: "btn", href: opts.downloadUrl, download: opts.filename || "skill.py" }, "Download .py") : null,
        el("span", { class: "hint" }, opts.note || `${rows.length} lines · read-only · never executed by the Lab`));
    return el("div", { class: "src-viewer" }, bar, code);
}

function diffViewer(d) {
    if (d.missing) return el("div", { class: "msg warn" }, "A source is not available for one of the two entries.");
    if (d.identical) return el("div", { class: "msg info" }, "The two sources are identical.");
    const rows = d.lines.map((l) => {
        const cls = l.startsWith("+++") || l.startsWith("---") ? "df-file" : l.startsWith("@@") ? "df-hunk" : l.startsWith("+") ? "df-add" : l.startsWith("-") ? "df-del" : "";
        return el("div", { class: `src-line ${cls}` }, el("span", { class: "src-text" }, l || " "));
    });
    return el("div", { class: "src-viewer" }, el("div", { class: "hint" }, `${d.added} lines added, ${d.removed} removed` + (d.same_normalized_hash ? " (same normalized hash)" : "") + (d.truncated ? " · diff truncated" : "")),
        el("div", { class: "src-code" }, rows));
}

// ---- evaluation inspector -----------------------------------------------------------------------------------------------------------------------------

const STAGE_TEXT = { passed: "passed", failed: "failed", not_run: "not reached", unknown: "no record" };
const STAGE_CLASS = { passed: "done", failed: "failed", not_run: "stopped", unknown: "" };

function renderEvaluation(box, ev, opts = {}) {
    box.replaceChildren();
    if (!ev.available) {
        box.append(el("div", { class: "msg info" }, ev.reason || "No evaluation report is recorded for this entry."));
        if (ev.screening) {
            const s = ev.screening;
            box.append(sectionBox("Development screening (from candidate.json)", kvTable([["Requirements met", s.requirements ? `${s.requirements.met} of ${s.requirements.total}` : null],
                ["Failed requirements", s.failed?.length ? s.failed.join(", ") : null], ["Last stage reached", s.last_stage]]), el("div", { class: "hint" }, s.note)));
        }
        return;
    }
    const p = ev.protocol;
    box.append(el("div", { class: "chips eval-head" },
        el("span", { class: `badge ${ev.accepted ? "done" : "failed"}` }, ev.accepted ? "accepted" : ev.status || "not accepted"),
        el("span", { class: "tag" }, `mode ${p.mode}${p.mode_inferred ? " (inferred)" : ""}`),
        el("span", { class: "tag", title: "protocol hash" }, p.hash ? `protocol ${shortHash(p.hash, 16)}` : "no protocol hash recorded"),
        p.version ? el("span", { class: "tag" }, `protocol version ${p.version}`) : null,
        el("span", { class: "tag" }, `evaluator ${p.evaluator_version ?? "?"}`),
        p.evidence_level ? el("span", { class: "tag" }, `evidence: ${p.evidence_level}`) : null,
        ev.untrusted ? el("span", { class: "badge stopped" }, "claimed by an imported package, not verified") : null));
    if (p.note) box.append(el("div", { class: "msg warn" }, p.note));
    box.append(el("div", { class: "hint" }, `Source: ${ev.source}. Reports from different protocols or reference policies are not directly comparable; compare only entries with the same protocol hash.`));

    // stage strip: a failed stage is not the same thing as a stage that was never reached
    box.append(el("div", { class: "stage-strip" }, ev.stages.map((s) => el("div", { class: `stage ${STAGE_CLASS[s.status]}`, title: s.status === "not_run" ? "never reached: an earlier stage failed or the evaluation stopped" : "" },
        el("div", { class: "stage-name" }, s.label), el("div", { class: "stage-state" }, STAGE_TEXT[s.status], s.total ? ` · ${s.met}/${s.total}` : "")))));
    if (ev.categories.length) box.append(el("div", { class: "chips" }, ev.categories.map((c) => el("span", { class: `tag ${c.passed === c.total ? "have" : ""}` }, `${c.category} ${c.passed}/${c.total}`))));
    if (ev.profile?.kind) box.append(el("div", { class: "hint" }, `Evaluator profile: ${ev.profile.kind}${ev.profile.basis ? " — " + ev.profile.basis : ""}`));

    let onlyFailed = false;
    const table = el("div", { class: "table-wrap" });
    const draw = () => {
        const groups = ev.stages.map((s) => [s, ev.requirements.filter((r) => r.stage === s.key && (!onlyFailed || !r.passed))]).concat(
            [[{ key: null, label: "Other", status: "unknown" }, ev.requirements.filter((r) => !ev.stages.some((s) => s.key === r.stage) && (!onlyFailed || !r.passed))]]);
        table.replaceChildren(el("table", { class: "data compact eval-table" },
            el("thead", {}, el("tr", {}, ["Requirement", "Measured", "Required", "Result", "Evidence"].map((h) => el("th", {}, h)))),
            ...groups.filter(([s, rows]) => rows.length || (!onlyFailed && s.key)).map(([s, rows]) => el("tbody", {},
                el("tr", { class: "stage-row" }, el("td", { colspan: 5 }, `${s.label} — `, el("span", { class: `badge ${STAGE_CLASS[s.status]}` }, STAGE_TEXT[s.status]),
                    rows.length ? "" : s.status === "not_run" ? "  no requirements were evaluated here because this stage was never reached" : "  no requirement recorded")),
                rows.map((r) => el("tr", { class: r.passed ? "" : "req-fail" },
                    el("td", {}, el("div", {}, r.label), el("div", { class: "hint mono" }, r.name)),
                    el("td", { class: "mono" }, valueText(r.value)), el("td", { class: "mono" }, (r.op ? r.op + " " : "") + valueText(r.threshold)),
                    el("td", {}, el("span", { class: `badge ${r.passed ? "done" : "failed"}` }, r.passed ? "pass" : "fail")),
                    el("td", { class: "hint" }, r.detail === null || r.detail === undefined ? "" : (typeof r.detail === "object" ? valueText(r.detail) : String(r.detail)))))))));
    };
    draw();
    box.append(el("div", { class: "actions" }, el("label", { class: "inline" }, el("input", { type: "checkbox", class: "switch", role: "switch", onchange: (e) => { onlyFailed = e.target.checked; draw(); } }), " show failed requirements only")), table);
    if (ev.evidence || ev.scenarios) box.append(sectionBox("Supporting evidence", ev.evidence ? el("pre", { class: "log" }, JSON.stringify(ev.evidence, null, 1)) : null,
        ev.scenarios ? el("pre", { class: "log" }, JSON.stringify(ev.scenarios, null, 1)) : null));
    const stageFacts = ev.stages.filter((s) => Object.keys(s.facts).length);
    if (stageFacts.length) box.append(el("details", { class: "advanced" }, el("summary", {}, "Stage facts recorded in the report"), stageFacts.map((s) => el("div", {}, el("b", {}, s.label), kvTable(Object.entries(s.facts))))));
    if (p.references.length) box.append(el("details", { class: "advanced" }, el("summary", {}, `Reference policies (${p.references.length})`),
        el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, ["name", "run", "algorithm", "reward objective", "model sha256"].map((h) => el("th", {}, h)))),
            el("tbody", {}, p.references.map((r) => el("tr", {}, ["name", "run", "algorithm", "reward_objective", "model_sha256"].map((k) => el("td", { class: "mono" }, r[k] ?? "—"))))))));
    if (ev.failure_examples.length) box.append(el("details", { class: "advanced" }, el("summary", {}, `Failure examples (${ev.failure_examples.length})`),
        ev.failure_examples.map((x) => el("pre", { class: "log" }, typeof x === "string" ? x : JSON.stringify(x, null, 1)))));
    if (ev.feedback) box.append(el("details", { class: "advanced" }, el("summary", {}, "Evaluator feedback text (what the agents were shown)"), el("pre", { class: "log" }, ev.feedback)));
}

// ---- a small chart for parameter sweeps (Chart.js, via charts.js's chartTheme) -------------------------------------------------------------------

// points: [{x, y, label, mark}] ; y is a share 0..1 unless yLabel says otherwise
function sweepChart(points, opts = {}) {
    const { color, font, tooltip } = chartTheme(true);
    const muted = color("--muted"), accent = color("--accent");
    const ys = points.map((p) => p.y).filter((v) => v !== null && v !== undefined);
    const sorted = points.filter((p) => p.y !== null && p.y !== undefined).sort((a, b) => a.x - b.x);
    const xs = [...new Set(points.map((p) => p.x))].sort((a, b) => a - b);
    const dot = (p) => (p.mark === "chosen" ? color("--ok") : p.mark === "default" ? color("--warn") : accent);
    if (!chartsAvailable()) return el("div", { class: "chart small sweep" }, el("h4", {}, opts.title || ""),
        el("div", { class: "plot empty-plot", style: "height:220px" }, CHART_MISSING));
    const canvas = el("canvas", { role: "img", "aria-label": opts.title || "parameter sweep" });
    const box = el("div", { class: "chart small sweep" }, el("h4", {}, opts.title || ""), el("div", { class: "plot", style: "height:220px" }, canvas));
    box._chart = new Chart(canvas, {
        type: "line",
        data: { datasets: [{
            data: sorted, parsing: false, borderColor: accent + "80", borderWidth: 1.5, tension: 0, clip: 8,      // the line at half opacity
            pointRadius: sorted.map((p) => (p.mark ? 6 : 4)), pointHoverRadius: sorted.map((p) => (p.mark ? 7 : 5)),
            pointBackgroundColor: sorted.map(dot), pointBorderColor: color("--panel"), pointBorderWidth: 1,
        }] },
        options: {
            responsive: true, maintainAspectRatio: false, animation: false, layout: { padding: { right: 8, top: 6 } },
            scales: {
                x: {
                    type: "linear", min: xs[0] === xs[xs.length - 1] ? xs[0] - 1 : xs[0], max: xs[0] === xs[xs.length - 1] ? xs[0] + 1 : xs[xs.length - 1],
                    afterBuildTicks: (axis) => { axis.ticks = xs.map((v) => ({ value: v })); },      // one tick per evaluated value
                    ticks: { color: muted, font, autoSkip: false, callback: (v) => valueText(v) },
                    title: { display: !!opts.xLabel, text: opts.xLabel || "", color: muted, font },
                    grid: { drawOnChartArea: false, drawTicks: false }, border: { color: color("--line-strong") },
                },
                y: {
                    min: opts.yMin ?? Math.min(0, ...ys), max: opts.yMax ?? Math.max(1, ...ys),
                    ticks: { color: muted, font, count: 5, callback: (v) => (Math.round(v * 100) / 100).toString() },
                    title: { display: !!opts.yLabel, text: opts.yLabel || "", color: muted, font },
                    grid: { color: color("--line"), drawTicks: false }, border: { display: false },
                },
            },
            plugins: {
                legend: { display: false },
                tooltip: { ...tooltip, displayColors: false, callbacks: {
                    title: () => "",
                    label: (item) => `${item.raw.label || ""} ${opts.xLabel || "value"} ${valueText(item.raw.x)} → ${valueText(item.raw.y)}`.trim(),
                } },
            },
        },
    });
    return box;
}

// ---- hybrid PPO usage -----------------------------------------------------------------------------------------------------------------------------------

function usageBars(u) {
    const rows = [["primitive actions", u.primitive_share, "var(--line-strong)"], ...Object.entries(u.skills).map(([n, s]) => [n, s.chosen_share, "var(--accent)"])];
    return el("div", { class: "usage" }, rows.map(([n, v, c]) => el("div", { class: "usage-row" }, el("span", { class: "mono" }, n),
        el("span", { class: "track" }, el("span", { class: "fill", style: `width:${Math.round(100 * (v || 0))}%;background:${c}` })), el("span", { class: "num" }, fmt.pct(v, 1)))));
}

function renderExperimentSkills(box, d, opts = {}) {
    box.replaceChildren();
    if (!d.hybrid) { box.append(el("div", { class: "hint" }, d.note || "This experiment did not use skills.")); return; }
    box.append(el("div", { class: "hint" }, d.hybrid.enabled ? "Recorded in the run's config.json, meta.json and telemetry files. Nothing here was recomputed." : "A hybrid configuration with an empty manifest: a standard-arm control that used no skills."));
    if (!d.skills.length) return;
    for (const c of d.caveats) box.append(el("div", { class: "msg warn" }, c));
    box.append(el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, ["action", "skill", "version", "sha256", "role", ""].map((h) => el("th", {}, h)))),
        el("tbody", {}, d.skills.map((s) => el("tr", {}, el("td", { class: "num" }, s.action_index ?? "—"), el("td", { class: "mono" }, s.skill_id), el("td", {}, s.version), el("td", { class: "mono" }, shortHash(s.sha256, 14) || "—"),
            el("td", {}, s.role), el("td", {}, s.entry_id ? el("a", { href: `/skills.html?id=${encodeURIComponent(s.entry_id)}` }, "open skill") : null))))));
    const u = d.usage_training;
    if (u) {
        box.append(el("h4", {}, "Selection over the whole training run (stochastic policy)"), usageBars(u),
            kvTable([["Decisions", fmt.int(u.decisions)], ["Skill selection rate", fmt.pct(u.skill_selection_rate, 1)], ["Never chosen", u.never_chosen?.length ? u.never_chosen.join(", ") : "none"],
                ["Skill runs (consecutive selections)", fmt.int(u.commitment.skill_runs)], ["Mean / longest run", `${fmt.num(u.commitment.mean_run_length, 2)} / ${u.commitment.max_run_length}`],
                ["Re-selection when still available", fmt.pct(u.commitment.reselect_rate, 1)], ["Run-length histogram", valueText(u.commitment.histogram)],
                ...Object.entries(u.skills).map(([n, s]) => [`${n} available / chosen when available`, `${fmt.pct(s.available_share, 1)} / ${fmt.pct(s.chosen_when_available, 1)}`])]));
    } else box.append(el("div", { class: "hint" }, "No hybrid_telemetry.json for this run: selection frequencies are not available."));
    if (d.usage_progress.length) {
        const skillNames = d.skills.map((s) => `${s.skill_id}@v${s.version}`);
        const suites = [...new Set(d.usage_progress.flatMap((r) => Object.keys(r.suites)))];
        box.append(el("h4", {}, "Use at each evaluation (hybrid_eval.jsonl; the evaluation policy, not training)"),
            el("div", { class: "table-wrap" }, el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, ["checkpoint", "suite", "decisions", "primitive", ...skillNames.map((n) => n + " chosen"), "mean run", "re-select"].map((h) => el("th", {}, h)))),
                el("tbody", {}, d.usage_progress.flatMap((r) => suites.filter((s) => r.suites[s]).map((s) => { const x = r.suites[s]; return el("tr", {}, el("td", {}, r.label), el("td", {}, s), el("td", { class: "num" }, fmt.int(x.decisions)),
                    el("td", { class: "num" }, fmt.pct(x.primitive_share, 1)), ...skillNames.map((n) => el("td", { class: "num" }, fmt.pct(x.skills[n]?.chosen_share, 1))),
                    el("td", { class: "num" }, fmt.num(x.commitment.mean_run_length, 2)), el("td", { class: "num" }, fmt.pct(x.commitment.reselect_rate, 0))); }))))));
    } else box.append(el("div", { class: "hint" }, "No hybrid_eval.jsonl: usage at evaluation time is not available."));
    if (d.circumstances) {
        const c = d.circumstances;
        box.append(el("h4", {}, `Circumstances of selection (${c.suite})`), el("div", { class: "hint" }, c.note + ` Source: ${c.file}.`));
        for (const [name, rows] of Object.entries(c.by_circumstance)) {
            box.append(el("b", {}, name), el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, ["bin", "steps", "primitive", "flee", "clone"].map((h) => el("th", {}, h)))),
                el("tbody", {}, Object.entries(rows).map(([bin, r]) => el("tr", {}, el("td", {}, bin), el("td", { class: "num" }, fmt.int(r.steps)), el("td", { class: "num" }, fmt.pct(r.primitive, 1)),
                    el("td", { class: "num" }, r.flee === null ? "—" : fmt.pct(r.flee, 1)), el("td", { class: "num" }, r.clone === null ? "—" : fmt.pct(r.clone, 1)))))));
        }
    } else box.append(el("div", { class: "hint" }, "No analysis file records the gameplay circumstances of selection for this run; the Lab does not compute them."));
}
