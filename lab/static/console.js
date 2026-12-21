// SkillForge Lab terminal: an activity console in a drawer above the status bar, on every page (loaded by shell.js).
// It shows what the Lab and SkillForge actually record: Lab job output with the real command line, server warnings and errors, discovery events
// and recorded LLM calls, and training telemetry read from the run's own files (lab/console.py, /api/console/*). The command line is a restricted
// SkillForge command set answered by the server: no shell, no Python. Everything from the server is untrusted text and is inserted with
// textContent only. Closing or clearing the console never stops a job or deletes a saved log.
(() => {
    "use strict";
    if (window.SFConsole) return;
    const KEY = "sf.console.v1", BUF = "sf.console.buf.v1", HIST = "sf.console.hist.v1";
    const MAX_ENTRIES = 4000, MAX_SAVED = 1500, MAX_DOM = 2000, MAX_HIST = 100;
    const POLL_OPEN = 2000, POLL_MIN = 6000, TELEMETRY_EVERY = 20;     // seconds between training summaries per run
    const STREAMS = [["all", "All"], ["training", "Training"], ["discovery", "Discovery"], ["llm", "LLM"], ["evaluation", "Evaluation"], ["replay", "Replay"], ["server", "Server"], ["cli", "CLI"]];
    const LOCAL = ["clear", "history", "watch", "queue", "credits"];
    // the `credits` screen: purely cosmetic, printed by the browser (no request, no state). The bold block-letter logo: 6 rows of 77
    // single-cell characters (rows padded to the same width); the lines under it are centred on that width.
    const CREDITS_LOGO = [
        "███████╗██╗  ██╗██╗██╗     ██╗     ███████╗ ██████╗ ██████╗  ██████╗ ███████╗",
        "██╔════╝██║ ██╔╝██║██║     ██║     ██╔════╝██╔═══██╗██╔══██╗██╔════╝ ██╔════╝",
        "███████╗█████╔╝ ██║██║     ██║     █████╗  ██║   ██║██████╔╝██║  ███╗█████╗  ",
        "╚════██║██╔═██╗ ██║██║     ██║     ██╔══╝  ██║   ██║██╔══██╗██║   ██║██╔══╝  ",
        "███████║██║  ██╗██║███████╗███████╗██║     ╚██████╔╝██║  ██║╚██████╔╝███████╗",
        "╚══════╝╚═╝  ╚═╝╚═╝╚══════╝╚══════╝╚═╝      ╚═════╝ ╚═╝  ╚═╝ ╚═════╝ ╚══════╝",
    ].join("\n");
    const centre = (t) => " ".repeat(Math.floor((77 - t.length) / 2)) + t;
    const CREDITS_REST = [["", "gap"], [centre("Made by:"), "by"], ["", "gap"], [centre("Download Complete"), "done"], ["", "gap"],
        [centre("NSCC IT Programming for AI"), "by"], ["", "gap"], [centre("2026"), "by"]];
    const CMDS = ["help", "status", "jobs", "logs", "models", "skills", "candidates", "runs", "capsets", "configs", "llm", ...LOCAL];
    const SUB = { llm: ["status", "models"], logs: ["files", "file"], jobs: ["all"], candidates: ["latest"], help: CMDS, watch: ["off"] };

    // ---- small helpers (standalone: replay.html has no common.js) ---------------------------------------------------------------------------------
    const h = (tag, attrs, ...kids) => {
        const n = document.createElement(tag);
        for (const [k, v] of Object.entries(attrs || {})) {
            if (v === null || v === undefined || v === false) continue;
            if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
            else if (k === "class") n.className = v;
            else n.setAttribute(k, v === true ? "" : v);
        }
        for (const c of kids.flat()) if (c !== null && c !== undefined && c !== false) n.append(c instanceof Node ? c : document.createTextNode(String(c)));
        return n;
    };
    const load = (k, d, store = localStorage) => { try { const v = JSON.parse(store.getItem(k)); return v ?? d; } catch { return d; } };
    const save = (k, v, store = localStorage) => { try { store.setItem(k, JSON.stringify(v)); } catch { /* full or private mode */ } };
    const pad = (n) => String(n).padStart(2, "0");
    const clock = (t) => { const d = new Date(t * 1000); return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`; };
    const int = (v) => (v === null || v === undefined ? "—" : Math.round(v).toLocaleString("en-US"));
    const num = (v, d = 1) => (v === null || v === undefined || v === "" || isNaN(v) ? "—" : Number(v).toFixed(d));
    const pct = (v, d = 0) => (v === null || v === undefined ? "—" : `${(100 * v).toFixed(d)}%`);
    const dur = (s) => { if (s === null || s === undefined || !isFinite(s)) return "—"; s = Math.max(0, Math.round(s)); const hh = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
        return hh ? `${hh}h ${pad(m)}m` : m ? `${m}m ${pad(s % 60)}s` : `${s}s`; };
    const steps = (v) => (v === null || v === undefined ? "—" : v >= 1e6 ? `${(v / 1e6).toFixed(2)}M` : v >= 1e3 ? `${(v / 1e3).toFixed(0)}k` : String(v));
    async function get(path) {
        const r = await fetch("/api/console/" + path);
        let d; try { d = await r.json(); } catch { d = { error: `HTTP ${r.status}` }; }
        if (!r.ok) throw new Error(d.error || `HTTP ${r.status}`);
        return d;
    }
    async function post(path, body) {
        const r = await fetch("/api/console/" + path, { method: "POST", headers: { "Content-Type": "application/json", "X-SkillForge-Console": "1" }, body: JSON.stringify(body) });
        let d; try { d = await r.json(); } catch { d = { error: `HTTP ${r.status}` }; }
        if (!r.ok) throw new Error(d.error || `HTTP ${r.status}`);
        return d;
    }
    function lineLevel(s) {
        if (/^\[lab\] done \(/.test(s)) return "ok";
        if (/^\[lab\] (failed|stopped|not started)/.test(s)) return "error";
        if (/\b(Traceback|Error|ERROR|Exception|FAILED)\b/.test(s)) return "error";
        if (/\b(warn|Warning|WARNING|deprecated)\b/i.test(s)) return "warn";
        return null;
    }

    // ---- syntax highlighting (spans built from text; never innerHTML) ----------------------------------------------------------------------------
    const PY_KW = /^(def|return|if|elif|else|for|while|in|not|and|or|is|None|True|False|lambda|break|continue|pass|import|from|as|class|with|try|except|finally|raise|yield|global)$/;
    function highlight(text, lang) {
        const out = document.createDocumentFragment();
        const re = lang === "json" ? /("(?:[^"\\]|\\.)*")(\s*:)?|(-?\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)|\b(true|false|null)\b/g
            : /(#[^\n]*)|("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')|(\b\d+(?:\.\d+)?\b)|(\b[A-Za-z_][A-Za-z0-9_]*\b)/g;
        let last = 0, m;
        const span = (cls, t) => out.append(h("span", { class: cls }, t));
        while ((m = re.exec(text))) {
            if (m.index > last) out.append(text.slice(last, m.index));
            if (lang === "json") {
                if (m[1]) { if (m[2]) { span("hl-key", m[1]); out.append(m[2]); } else span("hl-str", m[1]); }
                else if (m[3]) span("hl-num", m[3]); else span("hl-lit", m[4]);
            } else if (m[1]) span("hl-com", m[1]); else if (m[2]) span("hl-str", m[2]); else if (m[3]) span("hl-num", m[3]);
            else if (PY_KW.test(m[4])) span("hl-kw", m[4]); else out.append(m[4]);
            last = re.lastIndex;
        }
        if (last < text.length) out.append(text.slice(last));
        return out;
    }
    const code = (text, lang) => h("pre", {}, highlight(String(text ?? ""), lang));
    const json = (obj) => code(JSON.stringify(obj, null, 2), "json");
    const fold = (title, body, open = false) => h("details", open ? { open: true } : {}, h("summary", {}, title), body);
    // a long text collapsed by default; Python source and JSON highlighted
    function textBlock(title, text, opts = {}) {
        const s = String(text ?? "");
        const lang = opts.lang || (/^\s*[{[]/.test(s) ? "json" : null);
        let shown = s;
        if (lang === "json") { try { shown = JSON.stringify(JSON.parse(s), null, 2); } catch { /* recorded as text */ } }
        return fold(`${title} (${s.length.toLocaleString("en-US")} characters)`, lang ? code(shown, lang) : h("pre", {}, shown), opts.open);
    }

    // ---- state ---------------------------------------------------------------------------------------------------------------------------------
    const ui = Object.assign({ open: false, min: false, max: false, height: 300, stream: "all", job: "", run: "", cand: "", role: "", level: "", q: "", auto: true, watch: [] },
        load(KEY, {}));
    const saved = load(BUF, { entries: [], cursor: null, track: {} }, sessionStorage);
    let entries = Array.isArray(saved.entries) ? saved.entries : [];
    let cursor = saved.cursor || { boot: null, jobs: {}, server: 0, runs: {} };
    let track = saved.track || {};                 // per job/run: last status, telemetry summary time, counts
    let hist = load(HIST, []), histPos = -1, pending = load("sf.console.pending.v1", null, sessionStorage);
    let seq = entries.reduce((m, e) => Math.max(m, e.id || 0), 0);
    let root = null, out = null, input = null, hint = null, badge = null, termBtn = null, timer = null, polling = false, unseenErrors = 0;
    const known = { jobs: new Map(), runs: new Map(), roles: new Set() };
    for (const e of entries) remember(e);

    function remember(e) {
        if (e.job) known.jobs.set(String(e.job), known.jobs.get(String(e.job)) || e.jobLabel || `job ${e.job}`);
        if (e.run) known.runs.set(e.run, e.run.split("/").pop());
        if (e.role) known.roles.add(e.role);
    }
    function persistUI() { save(KEY, ui); }
    let saveTimer = null;
    function persistBuffer() {
        clearTimeout(saveTimer);
        saveTimer = setTimeout(() => save(BUF, { entries: entries.slice(-MAX_SAVED).map((e) => (e.d && e.d.type === "table" && e.d.rows.length > 60 ? { ...e, d: { ...e.d, rows: e.d.rows.slice(0, 60), more: (e.d.more || 0) + e.d.rows.length - 60 } } : e)), cursor, track }, sessionStorage), 800);
    }

    // ---- entries --------------------------------------------------------------------------------------------------------------------------------
    // e: {t, s: stream, lv: level, src, o: origin (process | app | model | evaluator | external), text, job, run, cand, role, d: detail}
    function add(e) {
        e.id = ++seq;
        e.t = e.t || Date.now() / 1000;
        entries.push(e);
        remember(e);
        if (entries.length > MAX_ENTRIES) entries.splice(0, entries.length - MAX_ENTRIES);
        if (e.lv === "error" && (!ui.open || ui.min)) { unseenErrors++; renderBadge(); }
        if (out && passes(e)) appendRow(e);
        return e;
    }
    function passes(e) {
        if (ui.stream !== "all" && e.s !== ui.stream) return false;
        if (ui.job && String(e.job || "") !== ui.job) return false;
        if (ui.run && e.run !== ui.run) return false;
        if (ui.cand && !String(e.cand || "").toLowerCase().includes(ui.cand.toLowerCase())) return false;
        if (ui.role && e.role !== ui.role) return false;
        if (ui.level && !(ui.level === "problems" ? (e.lv === "error" || e.lv === "warn") : e.lv === ui.level)) return false;
        if (ui.q && !`${e.text} ${e.src}`.toLowerCase().includes(ui.q.toLowerCase())) return false;
        return true;
    }
    const ORIGIN = { model: "model output", evaluator: "evaluator", app: "application", process: "stdout+stderr", external: "external files" };
    function rowNode(e) {
        const tx = h("span", { class: "tx" });
        if (e.o && e.o !== "process") tx.append(h("span", { class: `tag ${e.o}`, title: {
            model: "recorded LLM activity: the model's reply is inside the details", evaluator: "measured by the SkillForge evaluator",
            app: "a status message of the Lab or SkillForge, not model output", external: "read from files a process outside the Lab writes" }[e.o] || "" }, ORIGIN[e.o] || e.o));
        if (e.credits) tx.append(creditsNode()); else tx.append(e.text);
        if (e.d && e.d.type === "table") tx.append(tableNode(e.d));
        const row = h("div", { class: `cs-row lv-${e.lv || "info"}${e.d && e.d.type !== "table" ? " has-detail" : ""}`, "data-id": e.id },
            h("span", { class: "ts" }, clock(e.t)), h("span", { class: "src", title: e.src }, e.src || ""), tx);
        if (e.d && e.d.type !== "table") tx.addEventListener("click", (ev) => { if (!window.getSelection().toString()) toggleDetail(row, e); ev.stopPropagation(); });
        return row;
    }
    function creditsNode() {
        return h("div", { class: "cs-credits" }, h("div", { class: "logo" }, CREDITS_LOGO),
            ...CREDITS_REST.map(([t, k]) => h("div", { class: k }, t || "\u00a0")));
    }
    function tableNode(t) {
        return h("table", { class: "cs-table" }, h("thead", {}, h("tr", {}, t.columns.map((c) => h("th", {}, c)))),
            h("tbody", {}, t.rows.map((r) => h("tr", {}, r.map((c) => h("td", { title: String(c) }, String(c)))))),
            t.more ? h("tfoot", {}, h("tr", {}, h("td", { colspan: t.columns.length }, `… ${t.more} more`))) : null);
    }
    function appendRow(e) {
        if (out.firstElementChild && !out.firstElementChild.dataset.id) out.firstElementChild.remove();      // the empty-state line
        out.append(rowNode(e));
        while (out.childElementCount > MAX_DOM) out.firstElementChild.remove();
        if (ui.auto) out.scrollTop = out.scrollHeight;
    }
    function renderAll() {
        if (!out) return;
        const rows = entries.filter(passes).slice(-MAX_DOM);
        out.replaceChildren(...(rows.length ? rows.map(rowNode) : [h("div", { class: "cs-row lv-muted" }, h("span"), h("span"), h("span", { class: "tx" },
            entries.length ? "Nothing matches these filters." : "Live activity of Lab jobs, discovery runs, LLM calls, training and the server appears here. Type help for commands."))]));
        out.scrollTop = out.scrollHeight;
        renderFilters();
        renderCounts();
    }

    // ---- details (fetched on demand) -----------------------------------------------------------------------------------------------------------
    async function toggleDetail(row, e) {
        const next = row.nextElementSibling;
        if (next && next.classList.contains("cs-detail")) { next.remove(); row.classList.remove("open"); return; }
        row.classList.add("open");
        const box = h("div", { class: "cs-detail" }, "Loading…");
        row.after(box);
        try {
            const d = e.d;
            if (d.type === "llm") box.replaceChildren(llmDetail(await get(`llm-call?dir=${encodeURIComponent(d.dir)}&i=${d.i}`)));
            else if (d.type === "cand") box.replaceChildren(candDetail(await get(`candidate?dir=${encodeURIComponent(d.dir)}&id=${encodeURIComponent(d.id)}`)));
            else if (d.type === "log") box.replaceChildren(logDetail(d, await get(`logfile?name=${encodeURIComponent(d.name)}&lines=${d.lines || 2000}`)));
            else if (d.type === "json") box.replaceChildren(json(d.data));
            else box.replaceChildren("No details recorded.");
        } catch (err) { box.replaceChildren(h("span", { class: "fail" }, err.message)); }
    }
    function kv(rows) {
        return h("table", {}, h("tbody", {}, rows.filter(([, v]) => v !== null && v !== undefined && v !== "").map(([k, v]) => h("tr", {}, h("th", {}, k), h("td", {}, v instanceof Node ? v : String(v))))));
    }
    function llmDetail(c) {
        const s = c.summary;
        const nodes = [kv([["Run", c.run], ["Agent role", s.role], ["Model / provider", `${s.model || "?"} / ${s.provider || "not recorded"}`], ["Candidate", s.candidate],
            ["Repair attempt", s.repair_attempt ? `${s.repair_attempt} (targeted repair of the same sample)` : s.repair_attempt === 0 ? "0 (first reply)" : null],
            ["Started", s.started ? new Date(s.started * 1000).toLocaleString() : null], ["Completed", s.finished ? new Date(s.finished * 1000).toLocaleString() : null],
            ["Latency", s.duration_s != null ? `${num(s.duration_s, 2)} s (model load ${num(s.load_s, 3)} s)` : null],
            ["Prompt tokens", s.prompt_tokens != null ? `${int(s.prompt_tokens)} (estimated ${int(s.est_prompt_tokens)})` : null], ["Completion tokens", int(s.completion_tokens)],
            ["Context used", s.context_used != null ? `${pct(s.context_used, 1)} of ${int(s.num_ctx)}` : null], ["Reply limit", s.max_tokens],
            ["Provider attempts", s.attempts], ["Termination", s.finish_reason], ["Result", s.ok ? "ok" : `failed: ${s.error || ""}`],
            ["Application parse", s.parse_ok === null || s.parse_ok === undefined ? null : s.parse_ok ? "readable" : `not usable: ${(s.parse_problems || []).join("; ")}`],
            ["Seed", s.seed], ["Streaming", "not available: the recorded reply is shown complete"]])];
        nodes.push(h("h4", {}, "Prompts the application sent"));
        for (const [i, m] of (c.messages || []).entries()) nodes.push(textBlock(`${i + 1}. ${m.role === "system" ? "System prompt (role text and knowledge sections)" : m.role === "user" ? "User prompt (objective, evidence, research, feedback, repair instructions)" : m.role}`, m.content));
        if ((c.knowledge_sections || []).length) nodes.push(fold(`Knowledge sections given to the ${s.role} (${c.knowledge_sections.length})`,
            h("table", {}, h("tbody", {}, c.knowledge_sections.map((k) => h("tr", {}, h("td", {}, k.id), h("td", {}, k.est_tokens ? `${k.est_tokens} tok` : "")))))));
        nodes.push(h("h4", {}, h("span", { class: "tag model" }, "model output"), "The model's reply, exactly as recorded"));
        nodes.push(textBlock("Raw response", c.response, { open: (c.response || "").length < 4000 }));
        const p = c.parse || {};
        nodes.push(h("h4", {}, h("span", { class: "tag app" }, "application"), "What the application read from the reply"));
        if (p.problems?.length) nodes.push(h("div", { class: "fail" }, p.problems.map((x) => h("div", {}, String(x)))));
        if (p.parsed?.source) nodes.push(fold("Composed source (parsed, with the application's skeleton/normalization)", code(p.parsed.source, "python"), true));
        if (p.parsed) nodes.push(fold("Parsed fields", json(Object.fromEntries(Object.entries(p.parsed).filter(([k]) => k !== "source")))));
        nodes.push(fold("Provider settings (credentials redacted)", json(c.settings || {})));
        if (c.schema) nodes.push(fold(`Structured output schema${c.schema_sha256 ? ` (sha256 ${String(c.schema_sha256).slice(0, 12)})` : ""}`, json(c.schema)));
        return h("div", {}, nodes);
    }
    function candDetail(c) {
        const cls = c.registered_as ? "accepted" : c.screened ? "screened" : "rejected";
        const nodes = [h("div", {}, h("span", { class: `claim ${cls}` }, c.claim || c.status || "not evaluated"), ` ${c.run} · ${c.candidate}`,
            c.failure_category ? ` · failure category ${c.failure_category}` : "", c.repair_attempts ? ` · ${c.repair_attempts} repair attempt(s)` : "")];
        if (c.screened && !c.registered_as) nodes.push(h("div", { class: "hint" }, "Development-screened: every development requirement passed, but this is not a production-accepted skill and it was not registered."));
        if ((c.requirements || []).length) nodes.push(h("h4", {}, h("span", { class: "tag evaluator" }, "evaluator"), "Requirements and measurements"),
            h("table", {}, h("thead", {}, h("tr", {}, ["requirement", "result", "value", "threshold"].map((x) => h("th", {}, x)))),
                h("tbody", {}, c.requirements.map((r) => h("tr", {}, h("td", {}, r.name), h("td", { class: r.passed ? "pass" : "fail" }, r.passed ? "pass" : "FAIL"),
                    h("td", {}, typeof r.value === "object" ? JSON.stringify(r.value) : String(r.value ?? "")), h("td", {}, `${r.op || ""} ${typeof r.threshold === "object" ? JSON.stringify(r.threshold) : r.threshold ?? ""}`))))));
        const nav = c.navigation;
        if (nav?.durations) nodes.push(h("h4", {}, "Option execution by duration"), h("table", {}, h("thead", {}, h("tr", {}, ["max steps", "vs random", "vs controller", "success", "decisive", "mean option steps", "life loss (cap/ctrl/rand)", "endings"].map((x) => h("th", {}, x)))),
            h("tbody", {}, Object.entries(nav.durations).map(([k, r]) => h("tr", {}, h("td", {}, k), h("td", {}, num(r.mean_vs_random, 2)), h("td", {}, num(r.mean_vs_controller, 2)), h("td", {}, pct(r.success_fraction)),
                h("td", {}, String(r.decisive_states ?? "")), h("td", {}, num(r.mean_option_steps, 1)),
                h("td", {}, r.life_loss_rate ? `${pct(r.life_loss_rate.capability)} / ${pct(r.life_loss_rate.controller)} / ${pct(r.life_loss_rate.random)}` : ""), h("td", {}, JSON.stringify(r.terminations || {})))))));
        const st = c.static_check;
        if (st && ((st.errors || []).length || (st.risks || []).length)) nodes.push(h("h4", {}, "Static validation"),
            h("div", {}, (st.errors || []).map((x) => h("div", { class: "fail" }, `error ${x.code}: ${x.message}`)), (st.risks || []).map((x) => h("div", {}, `risk ${x.code}: ${x.message}`))));
        const sc = c.screen || {};
        if ((sc.error_counts || []).length) nodes.push(h("h4", {}, "Runtime screening"), h("div", {}, sc.error_counts.map((x) => h("div", { class: "fail" }, `${x.error} ×${x.count}${x.first_state !== undefined ? ` (first in state ${x.first_state})` : ""}`))),
            sc.first_failing_state ? fold("First failing state", json(sc.first_failing_state)) : null);
        if (sc.mean_steps) nodes.push(h("div", {}, `Interpreter cost: mean ${int(sc.mean_steps)} steps per decision${sc.max_steps ? `, max ${int(sc.max_steps)}` : ""} (limits 8,000 mean, 20,000 per decision)`));
        if ((c.problems || []).length) nodes.push(h("h4", {}, "Problems"), h("div", {}, c.problems.map((x) => h("div", { class: "fail" }, String(x)))));
        if (c.normalization) nodes.push(h("div", {}, `Source normalized by ${c.normalization.version || "the application"} (${JSON.stringify(c.normalization)})`));
        if (c.source) nodes.push(fold("Source evaluated (skill.py)", code(c.source, "python"), true));
        for (const r of c.responses || []) nodes.push(h("div", {}, h("span", { class: "tag model" }, "model output"), textBlock(`Raw reply ${r.file}`, r.text)));
        if (c.feedback) nodes.push(h("div", {}, h("span", { class: "tag evaluator" }, "evaluator"), textBlock("Evaluator feedback", c.feedback)));
        if (c.critique) nodes.push(h("div", {}, h("span", { class: "tag model" }, "critic"), fold("Critic feedback", json(c.critique))));
        return h("div", {}, nodes);
    }
    function logDetail(d, r) {
        return h("div", {}, h("div", {}, `lab/logs/${r.name} · last ${r.lines.length} line(s) of the saved log`), h("pre", {}, r.lines.join("\n")));
    }

    // ---- turning poll answers into entries -----------------------------------------------------------------------------------------------------
    function jobLabel(j) { return `${j.kind} ${j.name}`; }
    function onJob(j) {
        const key = `job:${j.id}`, tr = track[key] || {};
        const src = `job ${j.id} · ${j.kind}`, base = { s: j.stream, job: j.id, jobLabel: jobLabel(j), src, run: j.run_dir || undefined };
        known.jobs.set(String(j.id), jobLabel(j));
        if (!tr.seen) {
            add({ ...base, lv: "muted", o: "app", text: `Lab job ${j.id}: ${j.kind} ${j.name} (${j.status}) · Lab-managed${j.log_file ? ` · saved log ${j.log_file}` : ""}`,
                d: j.log_file ? { type: "log", name: j.log_file.split("/").pop() } : null });
            add({ ...base, lv: "cmd", o: "app", text: j.command });                    // the command the job runs (or will run), as the Lab shows it
        }
        if (j.start > (tr.next ?? j.first) && tr.seen) add({ ...base, lv: "muted", o: "app", text: `… ${j.start - (tr.next ?? j.first)} line(s) not kept in memory; the saved log has them${j.log_file ? ` (${j.log_file})` : ""}` });
        const quiet = !tr.seen && j.status !== "running" && j.lines.length > 8;     // a finished job seen for the first time: its last lines only
        if (quiet) add({ ...base, lv: "muted", o: "app", text: `(${j.total} line(s) of output; the last 6 follow, all of it is in the saved log)`, d: j.log_file ? { type: "log", name: j.log_file.split("/").pop() } : null });
        const lines = quiet ? [j.lines[0], ...j.lines.slice(-6)] : j.lines;
        for (const [i, line] of lines.entries()) {
            const m = /^\[lab\] (.*)$/.exec(line);
            if (m && i === 0 && j.start === 0 && m[1] === j.command) continue;          // the job's first line repeats its command (shown above)
            else add({ ...base, lv: lineLevel(line), o: m ? "app" : "process", text: line });
        }
        if (tr.seen && tr.status !== j.status) {
            const lv = j.status === "done" ? "ok" : j.status === "failed" ? "error" : j.status === "stopped" ? "warn" : "info";
            add({ ...base, lv, o: "app", text: `job ${j.id} ${j.kind} ${j.name}: ${tr.status} → ${j.status}${j.exit_code !== null && j.exit_code !== undefined ? ` (exit code ${j.exit_code})` : ""}${j.error ? ` · ${j.error}` : ""}` });
        }
        if (j.telemetry) onTelemetry(j.telemetry, { ...base, s: "training" }, key);
        track[key] = { ...track[key], seen: true, status: j.status, next: j.next };
        cursor.jobs[String(j.id)] = j.next;
        if (j.run_dir) watchRun(j.run_dir, false);
    }
    function onTelemetry(t, base, key) {
        const tr = track[key] || {}, now = Date.now() / 1000;
        if (t.timesteps !== null && t.timesteps !== undefined && t.timesteps !== tr.ts && now - (tr.tsAt || 0) >= TELEMETRY_EVERY) {
            const ts = t.train_stats || {};
            add({ ...base, lv: null, o: base.o || "app", text: `${t.algorithm} ${t.run}: ${steps(t.timesteps)} / ${steps(t.total)} steps${t.total ? ` (${pct(t.timesteps / t.total)})` : ""} · ${int(t.fps)} steps/s · elapsed ${dur(t.elapsed)}`
                + `${t.eta_seconds !== undefined ? ` · ETA ${dur(t.eta_seconds)}` : ""} · episode reward ${num(t.ep_rew_mean, 2)} · episode length ${num(t.ep_len_mean, 0)}`
                + (Object.keys(ts).length ? ` · ${Object.entries(ts).map(([k, v]) => `${k} ${num(v, 4)}`).join(" · ")}` : ""), d: { type: "json", data: t } });
            tr.ts = t.timesteps; tr.tsAt = now;
        }
        if (t.checkpoints > (tr.ck ?? t.checkpoints)) add({ ...base, lv: "ok", o: base.o || "app", text: `${t.run}: checkpoint saved (${t.checkpoints} in total)` });
        tr.ck = t.checkpoints;
        if (t.eval_rows > (tr.ev ?? 0)) {
            const e = t.latest_eval || {};
            const suites = [...new Set(Object.keys(e).filter((k) => k.endsWith("_score")).map((k) => k.replace(/_score$/, "")))];
            add({ ...base, lv: "ok", o: "evaluator", text: `${t.run}: evaluation ${e.label === "final" ? "(final)" : `at ${steps(e.timesteps)} steps`}: `
                + (suites.map((s) => `${s} score ${int(e[`${s}_score`])}, completion ${pct(e[`${s}_completion_rate`])}, pellets ${pct(e[`${s}_first_level_fraction`], 1)}, deaths ${num(e[`${s}_deaths`], 2)}`).join(" · ") || "recorded"), d: { type: "json", data: e } });
        }
        tr.ev = t.eval_rows;
        const hy = t.hybrid;
        if (hy && hy.evaluations > (tr.hy ?? 0) && hy.latest) {
            const parts = Object.entries(hy.latest.suites || {}).map(([s, v]) => `${s}: capability selected in ${pct(v.selection_rate, 1)} of decisions, ${pct(v.capability_step_share, 1)} of environment steps under capability control`
                + Object.entries(v.capabilities || {}).map(([k, c]) => ` · ${k}: ${int(c.initiations)} initiations, mean ${num(c.mean_duration, 1)} steps, endings ${JSON.stringify(c.reasons || {})}`).join(""));
            add({ ...base, lv: null, o: "evaluator", text: `Hybrid PPO ${t.run} (max option steps ${hy.max_option_steps}) at ${steps(hy.latest.timesteps)}: ${parts.join(" | ") || "no capability telemetry"}`, d: { type: "json", data: hy.latest } });
        }
        if (hy) tr.hy = hy.evaluations;
        track[key] = tr;
    }
    const EV = {
        objective: (e) => [null, "app", `Objective selected: ${e.name} · situation ${e.situation} · metric ${e.metric} · min effect ${e.min_effect} · min coverage ${e.min_coverage} (${e.source})`],
        duplicate_objective: (e) => ["warn", "app", `Objective ${e.name} is a duplicate: ${e.reason}`],
        malformed_response: (e) => {
            const p = (e.problems || []).join(" | "), stat = /^static check/.test(p);
            return ["warn", "app", `${e.candidate || ""} ${e.role || ""} reply attempt ${e.attempt}: ${stat ? "static validation failed" : "reply not usable"}; targeted repair requested within the call budget · ${p.slice(0, 400)}`];
        },
        unreadable_sample: (e) => ["error", "app", `${e.candidate}: discarded (no usable reply within the repairs) · ${(e.problems || []).join(" | ").slice(0, 400)}`],
        unreadable_revision: (e) => ["error", "app", `${e.candidate} revision ${e.revision}: unreadable · ${(e.problems || []).join(" | ").slice(0, 300)}`],
        duplicate_candidate: (e) => ["warn", "evaluator", `${e.candidate}: same code as ${e.duplicate_of} (not evaluated again)`],
        behaviour_duplicate: (e) => ["warn", "evaluator", `${e.candidate}: same behaviour as ${e.duplicate_of} on development states (duplicate detection)`],
        shortlisted: (e) => [null, "evaluator", `${e.candidate}: shortlisted #${e.rank} for full evaluation (cheap screen: ${e.dev_passed ? "development requirements passed" : "not all development requirements passed"}, ${e.requirements_met} met)`],
        parameters_chosen: (e) => [null, "evaluator", `${e.candidate}: parameter optimization chose ${JSON.stringify(e.values)} after ${e.evaluations} development evaluation(s)`],
        optimization_skipped: (e) => ["muted", "app", `${e.candidate}: parameter optimization skipped (${e.reason})`],
        evaluated: (e) => e.status === "accepted" ? ["ok", "evaluator", `${e.candidate}: ACCEPTED (last stage ${e.last_stage})`]
            : e.status === "screened" ? ["ok", "evaluator", `${e.candidate}: development-screened, every development stage passed. NOT production-accepted and not registered (confirmation is a separate step)`]
            : ["error", "evaluator", `${e.candidate}: rejected at ${e.last_stage} · failed ${(e.failed || []).join(", ") || "—"}`],
        critic_unusable: (e) => ["warn", "app", `${e.candidate}: critic reply unusable · ${(e.problems || []).join(" | ").slice(0, 300)}`],
        critic_unavailable: (e) => ["warn", "app", `${e.candidate}: critic unavailable (${e.reason})`],
        knowledge_over_budget: (e) => ["warn", "app", `knowledge for ${e.role} is ${e.est_tokens} tokens, over its budget of ${e.budget_tokens}`],
        no_valid_objective: (e) => ["error", "app", `no valid objective (${e.reason})`],
        aborted: (e) => ["error", "app", `run aborted: ${e.reason}`],
        finished: (e) => [/accepted/.test(e.status || "") ? "ok" : "warn", "app", `Discovery run finished: ${e.status}`],
    };
    // a candidate record (candidate.json): what events.jsonl does not say. Evaluated candidates are reported by their "evaluated" event instead.
    function candText(c) {
        const tag = c.failure_category ? `[${c.failure_category}] ` : "";
        const extra = [c.repair_attempts ? `${c.repair_attempts} repair attempt(s)` : null, c.normalized ? "source normalized by the application" : null,
            c.mean_steps ? `cost ${int(c.mean_steps)} interpreter steps per decision` : null, c.static_risks ? `${c.static_risks} static risk(s) noted` : null].filter(Boolean).join(" · ");
        const tail = extra ? ` · ${extra}` : "";
        switch (c.outcome) {
            case "accepted": case "rejected": case "screened": return null;
            case "static_invalid": return ["error", `${c.candidate}: ${tag}static validation failed${c.repair_attempts ? ` after ${c.repair_attempts} targeted repair(s)` : ""}: ${(c.static_errors || [])[0] || (c.problems || [])[0] || ""}`.slice(0, 600)];
            case "unreliable": {
                const e = (c.runtime_errors || [])[0];
                return ["error", `${c.candidate}: ${tag}runtime screening failed${e ? `: ${e.error} (×${e.count})` : ""} · failed ${(c.failed || []).join(", ")}${tail}`];
            }
            case "behaviour_duplicate": return ["warn", `${c.candidate}: ${tag}duplicate behaviour of ${c.duplicate_of || "an earlier candidate"} on development states (not evaluated further)${tail}`];
            case "duplicate": case "code_duplicate": return ["warn", `${c.candidate}: ${tag}same code as ${c.duplicate_of || "an earlier candidate"}`];
            case "screened_candidate": return [(c.failed || []).length ? "warn" : null, `${c.candidate}: ${tag}passed static validation and runtime screening; behavioural screening `
                + ((c.failed || []).length ? `failed ${(c.failed || []).join(", ")}` : "passed (not yet fully evaluated)") + tail];
            default: return [null, `${c.candidate}: ${tag}${c.outcome || "recorded"}${(c.failed || []).length ? ` · failed ${c.failed.join(", ")}` : ""}${tail}`];
        }
    }
    function onRun(r) {
        const key = `run:${r.dir}`, tr = track[key] || {}, hd = r.header || {};
        const ext = r.source === "external", base = { s: "discovery", run: r.dir, src: `${ext ? "external" : r.source === "lab" ? "lab job" : "watched"} · ${hd.run_id}` };
        if (!tr.seen) {
            add({ ...base, lv: "muted", o: ext ? "external" : "app", text: `Discovery run ${r.dir} · ${hd.methodology || "?"} methodology · ${hd.capability_kind} · protocol ${hd.protocol || "?"}`
                + ` · model ${hd.model || "?"} (${hd.provider || "provider not recorded"}, ${hd.backend || "?"} backend) · knowledge ${hd.knowledge || "?"} · ${hd.search || "?"} search`
                + `${hd.sampling_budget ? ` · LLM call budget ${hd.sampling_budget} programmer calls per objective, repairs included` : ""}${hd.screen_only ? " · development screening only (no confirmatory seeds, nothing registered)" : ""}`
                + (ext ? " · started outside the Lab: seen through its files only, stdout/stderr not available" : "") + ` · ${r.calls_note}`, d: { type: "json", data: hd } });
        }
        for (const e of r.events) {
            const f = EV[e.kind];
            const [lv, o, text] = f ? f(e) : [null, "app", `${e.kind}: ${JSON.stringify(e).slice(0, 300)}`];
            const t0 = hd.started ? Date.parse(hd.started) / 1000 : null;
            add({ ...base, t: t0 && e.t !== undefined ? t0 + e.t : undefined, lv, o: ext && o === "app" ? "external" : o, text, cand: e.candidate, role: e.role,
                d: e.candidate && /^(evaluated|shortlisted|behaviour_duplicate|unreadable_sample|duplicate_candidate)$/.test(e.kind) ? { type: "cand", dir: r.dir, id: e.candidate } : { type: "json", data: e } });
        }
        if (r.candidates) {
            const seen = tr.cands || {};
            for (const c of r.candidates) {
                const sig = `${c.outcome}|${c.failure_category}|${(c.failed || []).length}`;
                if (seen[c.candidate] === sig) continue;
                seen[c.candidate] = sig;
                const m = candText(c);
                if (m) add({ ...base, lv: m[0], o: ext ? "external" : "evaluator", cand: c.candidate, text: m[1], d: { type: "cand", dir: r.dir, id: c.candidate } });
            }
            tr.cands = seen;
        }
        if (r.calls.length) {
            const prog = r.calls_total;
            add({ s: "llm", run: r.dir, src: base.src, lv: "muted", o: "app", text: `${r.calls.length} recorded LLM call(s) (${prog} recorded so far`
                + `${hd.sampling_budget ? `; budget ${hd.sampling_budget} programmer calls per objective` : ""}). ${r.calls_note || ""}` });
        }
        for (const c of r.calls) {
            const meta = c.meta || {};
            add({ s: "llm", run: r.dir, cand: c.candidate, role: c.role, src: `${c.role || "?"} · ${hd.run_id}`, t: c.finished || c.started,
                lv: !c.ok ? "error" : c.parse_ok === false ? "warn" : null, o: "model",
                text: `${c.role} agent · ${c.model || "?"} (${c.provider || "provider not recorded"}) · ${hd.methodology || "?"} · ${hd.knowledge || "?"}${c.candidate ? ` · ${c.candidate}` : ""}`
                    + `${meta.revision ? ` rev ${meta.revision}` : ""}${c.repair_attempt ? ` · repair attempt ${c.repair_attempt}` : ""} · prompt ${int(c.prompt_tokens)} tok · completion ${int(c.completion_tokens)} tok`
                    + `${c.context_used != null ? ` · context ${pct(c.context_used, 0)}` : ""} · ${num(c.duration_s, 2)} s · finish ${c.finish_reason || "—"}${c.attempts > 1 ? ` · ${c.attempts} provider attempts` : ""}`
                    + `${!c.ok ? ` · ERROR ${c.error || ""}` : c.parse_ok === false ? ` · reply not usable: ${(c.parse_problems || [])[0] || ""}` : ""}`,
                d: { type: "llm", dir: r.dir, i: c.index } });
        }
        if (r.finished && !tr.finished && tr.seen) add({ ...base, lv: "ok", o: ext ? "external" : "app", text: `Discovery run ${r.dir} has a result: ${r.status}` });
        track[key] = { seen: true, finished: r.finished, cands: tr.cands };
        cursor.runs[r.dir] = { e: r.events_next, c: r.calls_next, k: r.candidates_sig };
    }
    function onExternal(x) {
        if (!x) return;
        for (const t of x.training) {
            const key = `ext:${t.run}`;
            if (!track[key]?.seen) add({ s: "training", src: `external · ${t.run}`, lv: "muted", o: "external", text: `Training run ${t.run} is active outside the Lab (progress.csv written ${t.age_s} s ago). `
                + "It is followed through its files only; its stdout and stderr are not available, and the console cannot stop or change it." });
            track[key] = { ...track[key], seen: true };
            onTelemetry(t.telemetry, { s: "training", src: `external · ${t.run}`, o: "external" }, key);
        }
    }

    // ---- polling --------------------------------------------------------------------------------------------------------------------------------
    async function poll() {
        if (polling || !ui.open || document.hidden) return;
        polling = true;
        try {
            const c = { ...cursor, watch: ui.watch, external: true };
            const d = await get(`poll?c=${encodeURIComponent(JSON.stringify(c))}`);
            if (d.boot !== cursor.boot) {
                if (cursor.boot) add({ s: "server", src: "server", lv: "warn", o: "app", text: "The Lab server restarted: job numbers start again; earlier jobs' output stays in their saved logs (logs files)." });
                cursor = { boot: d.boot, jobs: {}, server: 0, runs: cursor.runs || {} };
                for (const k of Object.keys(track)) if (k.startsWith("job:")) delete track[k];
            }
            for (const j of d.jobs) onJob(j);
            for (const e of d.server.entries) add({ s: "server", src: "server", lv: e.level === "warn" ? "warn" : e.level === "error" ? "error" : null, o: "app", t: e.t, text: e.text, d: e.detail ? { type: "json", data: e.detail } : null });
            cursor.server = d.server.seq;
            for (const r of d.runs) onRun(r);
            onExternal(d.external);
            if (root) root.querySelector(".cs-conn").textContent = "";
            renderCounts();
            renderFilters();
            persistBuffer();
        } catch (e) {
            if (root) root.querySelector(".cs-conn").textContent = `server not reachable (${e.message})`;
        } finally { polling = false; }
    }
    function schedule() {
        clearTimeout(timer);
        if (!ui.open) return;
        timer = setTimeout(async () => { await poll(); schedule(); }, ui.min ? POLL_MIN : POLL_OPEN);
    }
    function watchRun(dir, announce = true) {
        if (!dir || ui.watch.includes(dir)) return;
        ui.watch = [...ui.watch.slice(-5), dir];
        persistUI();
        if (announce) add({ s: "discovery", run: dir, src: "console", lv: "muted", o: "app", text: `Watching ${dir}: its events and recorded LLM calls appear in Discovery and LLM.` });
    }

    // ---- the drawer -----------------------------------------------------------------------------------------------------------------------------
    const ICON = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><rect x="1.5" y="2.5" width="13" height="11" rx="1.5"/><path d="M4.5 6l2.5 2-2.5 2M8.5 10.5h3"/></svg>';
    function icon() { const s = document.createElement("span"); s.style.display = "inline-flex"; s.insertAdjacentHTML("afterbegin", ICON); return s; }   // a constant, not server text
    function build() {
        if (root) return;
        root = h("section", { id: "sf-console", role: "region", "aria-label": "SkillForge terminal", hidden: true });
        const grip = h("div", { class: "cs-grip", title: "drag to resize", role: "separator", "aria-orientation": "horizontal" });
        grip.addEventListener("mousedown", startDrag);
        const streams = h("div", { class: "cs-streams", role: "tablist" }, STREAMS.map(([k, label]) => h("button", { type: "button", "data-stream": k, role: "tab", onclick: () => { ui.stream = k; persistUI(); renderAll(); } }, label, h("span", { class: "n" }))));
        const ctl = (id, label, title, fn) => h("button", { type: "button", class: "cs-ctl", id, title, "aria-label": title, onclick: fn }, label);
        const head = h("div", { class: "cs-head" }, h("span", { class: "cs-title" }, icon(), "Terminal"), streams, h("span", { class: "cs-spacer" }), h("span", { class: "cs-conn", style: "color:var(--bad)" }),
            ctl("cs-auto", "Autoscroll", "pause or resume automatic scrolling", () => { ui.auto = !ui.auto; persistUI(); renderHead(); if (ui.auto) out.scrollTop = out.scrollHeight; }),
            ctl("cs-copysel", "Copy selection", "copy the selected output", () => copy(window.getSelection().toString() || "", "selection")),
            ctl("cs-copyall", "Copy log", "copy every line shown with these filters", () => copy(entries.filter(passes).map((e) => `${clock(e.t)} [${e.src}] ${e.text}`).join("\n"), "log")),
            ctl("cs-logs", "Saved logs", "list the complete saved logs of Lab jobs (lab/logs)", () => command("logs files")),
            ctl("cs-clear", "Clear", "clear the displayed output (saved logs and records are not touched)", clearOut),
            ctl("cs-min", "–", "minimize", () => { ui.min = !ui.min; ui.max = false; apply(); }),
            ctl("cs-max", "□", "maximize", () => { ui.max = !ui.max; ui.min = false; apply(); }),
            ctl("cs-close", "×", "close (running jobs continue)", () => setOpen(false)));
        const f = h("div", { class: "cs-filters" },
            "Job", h("select", { id: "cs-f-job", "aria-label": "job filter", onchange: (e) => { ui.job = e.target.value; persistUI(); renderAll(); } }),
            "Run", h("select", { id: "cs-f-run", "aria-label": "discovery run filter", onchange: (e) => { ui.run = e.target.value; persistUI(); renderAll(); } }),
            "Agent", h("select", { id: "cs-f-role", "aria-label": "agent role filter", onchange: (e) => { ui.role = e.target.value; persistUI(); renderAll(); } }),
            "Candidate", h("input", { id: "cs-f-cand", type: "text", placeholder: "0_s3", spellcheck: "false", style: "width:80px", oninput: (e) => { ui.cand = e.target.value.trim(); persistUI(); renderAll(); } }),
            "Severity", h("select", { id: "cs-f-level", "aria-label": "severity filter", onchange: (e) => { ui.level = e.target.value; persistUI(); renderAll(); } },
                [["", "any"], ["problems", "warnings and errors"], ["error", "errors"], ["warn", "warnings"], ["ok", "success"]].map(([v, l]) => h("option", { value: v }, l))),
            h("input", { id: "cs-search", class: "cs-search", type: "search", placeholder: "search output", spellcheck: "false", oninput: (e) => { ui.q = e.target.value; persistUI(); renderAll(); } }),
            h("button", { type: "button", class: "cs-ctl", onclick: () => { Object.assign(ui, { job: "", run: "", cand: "", role: "", level: "", q: "" }); persistUI(); syncInputs(); renderAll(); } }, "Reset filters"),
            h("span", { class: "cs-note", title: "how the console gets its data" }, "Lab jobs: live output · discovery: events live, LLM calls after each objective · external runs: their files only"));
        out = h("div", { class: "cs-out", tabindex: 0, "aria-live": "off" });
        input = h("input", { type: "text", id: "cs-input", spellcheck: "false", autocomplete: "off", "aria-label": "SkillForge command", placeholder: "help · status · jobs · candidates latest · llm status … (Tab completes)" });
        input.addEventListener("keydown", onKey);
        input.addEventListener("input", () => { if (pending && input.value !== pending.cmd) setHint(pending ? "Edited: the console runs no shell commands, so an edited command is not executed. Change the form on the page and send it again, or restore it with the up arrow." : ""); });
        hint = h("div", { class: "cs-hint", id: "cs-hint" });
        root.append(grip, head, f, out, hint, h("div", { class: "cs-input" }, h("span", { class: "prompt" }, "skillforge>"), input));
        document.body.append(root);
        syncInputs();
        renderHead();
        renderAll();
    }
    function syncInputs() {
        if (!root) return;
        root.querySelector("#cs-f-cand").value = ui.cand; root.querySelector("#cs-search").value = ui.q; root.querySelector("#cs-f-level").value = ui.level;
    }
    function fillSelect(sel, items, cur, anyLabel) {
        const sig = JSON.stringify([items, cur]);
        if (sel._sig === sig) return;
        sel._sig = sig;
        sel.replaceChildren(h("option", { value: "" }, anyLabel), ...items.map(([v, l]) => h("option", { value: v }, l)));
        sel.value = items.some(([v]) => v === cur) ? cur : "";
    }
    function renderFilters() {
        if (!root) return;
        fillSelect(root.querySelector("#cs-f-job"), [...known.jobs].sort((a, b) => Number(b[0]) - Number(a[0])).map(([id, l]) => [id, `${id} · ${l}`]), ui.job, "all jobs");
        fillSelect(root.querySelector("#cs-f-run"), [...known.runs].map(([d, l]) => [d, l]), ui.run, "all runs");
        fillSelect(root.querySelector("#cs-f-role"), [...known.roles].sort().map((r) => [r, r]), ui.role, "all agents");
    }
    function renderCounts() {
        if (!root) return;
        const n = {};
        for (const e of entries) n[e.s] = (n[e.s] || 0) + 1;
        for (const b of root.querySelectorAll(".cs-streams button")) {
            const k = b.dataset.stream;
            b.classList.toggle("on", k === ui.stream);
            b.setAttribute("aria-selected", k === ui.stream ? "true" : "false");
            b.querySelector(".n").textContent = k === "all" ? "" : n[k] ? String(n[k]) : "";
        }
    }
    function renderHead() {
        if (!root) return;
        root.querySelector("#cs-auto").classList.toggle("on", !ui.auto);
        root.querySelector("#cs-auto").textContent = ui.auto ? "Autoscroll" : "Autoscroll paused";
    }
    function renderBadge() { if (badge) badge.textContent = unseenErrors ? String(Math.min(unseenErrors, 99)) : ""; }
    function apply() {
        build();
        const maxH = Math.max(160, window.innerHeight - 60);
        const height = ui.min ? 34 : ui.max ? maxH : Math.max(140, Math.min(ui.height, maxH));
        root.hidden = !ui.open;
        root.classList.toggle("minimized", ui.min);
        document.documentElement.style.setProperty("--console-h", ui.open ? `${height}px` : "0px");
        document.body.classList.toggle("console-open", ui.open);
        if (termBtn) { termBtn.classList.toggle("on", ui.open); termBtn.setAttribute("aria-expanded", ui.open ? "true" : "false"); }
        root.querySelector("#cs-min").textContent = ui.min ? "▴" : "–";
        root.querySelector("#cs-min").title = ui.min ? "restore" : "minimize";
        root.querySelector("#cs-max").textContent = ui.max ? "❐" : "□";
        root.querySelector("#cs-max").title = ui.max ? "restore size" : "maximize";
        if (ui.open && !ui.min) { unseenErrors = 0; renderBadge(); }
        persistUI();
        schedule();
        if (ui.open && !ui.min) out.scrollTop = out.scrollHeight;
    }
    function setOpen(on) {
        ui.open = on;
        if (on) ui.min = false;
        apply();
        if (on) { poll(); input.focus({ preventScroll: true }); }
    }
    let dragAt = null;
    function startDrag(ev) {
        ev.preventDefault();
        dragAt = { y: ev.clientY, h: root.getBoundingClientRect().height };
        root.classList.add("dragging");
        const move = (e) => { ui.max = false; ui.min = false; ui.height = Math.round(Math.max(140, Math.min(window.innerHeight - 60, dragAt.h + dragAt.y - e.clientY))); apply(); };
        const up = () => { root.classList.remove("dragging"); dragAt = null; window.removeEventListener("mousemove", move); window.removeEventListener("mouseup", up); persistUI(); };
        window.addEventListener("mousemove", move);
        window.addEventListener("mouseup", up);
    }
    function clearOut() {
        entries = [];
        persistBuffer();
        renderAll();
        add({ s: "cli", src: "console", lv: "muted", o: "app", text: "Display cleared. Saved logs, run records and LLM records are untouched; new activity continues to appear." });
    }
    async function copy(text, what) {
        if (!text) { setHint("Nothing selected to copy."); return; }
        try { await navigator.clipboard.writeText(text); }
        catch { const ta = h("textarea", {}, text); document.body.append(ta); ta.select(); document.execCommand("copy"); ta.remove(); }
        setHint(`Copied the ${what} (${text.split("\n").length} line(s)).`);
    }
    function setHint(t) { if (hint) hint.textContent = t; }

    // ---- the command line -----------------------------------------------------------------------------------------------------------------------
    function onKey(ev) {
        if (ev.key === "Enter") { ev.preventDefault(); const v = input.value; input.value = ""; command(v); return; }
        if (ev.key === "ArrowUp" || ev.key === "ArrowDown") {
            if (!hist.length) return;
            ev.preventDefault();
            histPos = ev.key === "ArrowUp" ? Math.min(hist.length - 1, histPos + 1) : Math.max(-1, histPos - 1);
            input.value = histPos < 0 ? "" : hist[hist.length - 1 - histPos];
            return;
        }
        if (ev.key === "Tab") { ev.preventDefault(); complete(); return; }
        if (ev.key === "Escape") { input.value = ""; setHint(""); }
    }
    function complete() {
        const v = input.value, parts = v.split(/\s+/);
        let options;
        if (parts.length <= 1) options = CMDS.filter((c) => c.startsWith(parts[0].toLowerCase()));
        else {
            const sub = SUB[parts[0].toLowerCase()] || [];
            const runs = ["watch", "candidates"].includes(parts[0].toLowerCase()) ? [...known.runs.keys()] : [];
            const jobs = parts[0].toLowerCase() === "logs" ? [...known.jobs.keys()] : [];
            options = [...sub, ...runs, ...jobs].filter((c) => c.startsWith(parts[parts.length - 1]));
        }
        if (options.length === 1) { parts[parts.length - 1] = options[0]; input.value = parts.join(" ") + " "; setHint(""); }
        else if (options.length) {
            const common = options.reduce((a, b) => { let i = 0; while (i < a.length && a[i] === b[i]) i++; return a.slice(0, i); });
            if (common.length > parts[parts.length - 1].length) { parts[parts.length - 1] = common; input.value = parts.join(" "); }
            setHint(options.slice(0, 30).join("   "));
        } else setHint("No completion. Type help for the commands.");
    }
    async function command(line) {
        const text = line.trim();
        if (!text) return;
        if (hist[hist.length - 1] !== text) { hist.push(text); if (hist.length > MAX_HIST) hist = hist.slice(-MAX_HIST); save(HIST, hist); }
        histPos = -1;
        setHint("");
        const word = text.split(/\s+/)[0].toLowerCase();
        if (pending && text === pending.cmd) return queuePending();
        add({ s: "cli", src: "you", lv: "input", o: null, text });
        if (word === "clear") return clearOut();
        if (word === "history") { add({ s: "cli", src: "console", lv: null, o: "app", text: hist.map((x, i) => `${String(i + 1).padStart(3)}  ${x}`).join("\n") || "(no history)" }); return; }
        if (word === "queue") return queuePending();
        if (word === "credits" && text.split(/\s+/).length === 1) { add({ s: "cli", src: "credits", lv: "credits", o: "app", text: "", credits: true }); return; }
        if (word === "watch") {
            const args = text.split(/\s+/).slice(1);
            if (args[0] === "off" && args[1]) { ui.watch = ui.watch.filter((d) => d !== args[1]); persistUI(); add({ s: "cli", src: "console", lv: "muted", o: "app", text: `No longer watching ${args[1]}.` }); return; }
            if (!args[0]) { add({ s: "cli", src: "console", lv: null, o: "app", text: ui.watch.length ? `Watching: ${ui.watch.join(", ")}` : "Not watching any run (watch <run dir>; runs lists them)." }); return; }
            try { await get(`run?dir=${encodeURIComponent(args[0])}&e=999999999&c=999999999`); }
            catch (e) { add({ s: "cli", src: "console", lv: "error", o: "app", text: e.message }); return; }
            delete cursor.runs[args[0]]; delete track[`run:${args[0]}`];
            watchRun(args[0]);
            ui.stream = "discovery"; ui.run = args[0]; persistUI(); renderAll(); poll();
            return;
        }
        try {
            const r = await post("cli", { line: text });
            for (const l of r.lines || []) add({ s: "cli", src: word, lv: l.level || null, o: "app", text: l.text, job: r.filter?.job });
            if (r.table) add({ s: "cli", src: word, lv: null, o: "app", text: "", d: { type: "table", ...r.table } });
            if (r.watch) known.runs.set(r.watch, r.watch.split("/").pop());
        } catch (e) { add({ s: "cli", src: word, lv: "error", o: "app", text: e.message }); }
    }
    function queuePending() {
        if (!pending) { add({ s: "cli", src: "queue", lv: "error", o: "app", text: "Nothing to queue. Use Send to Terminal beside a command on Training or Discovery first." }); return; }
        const span = document.querySelector("#command span"), btn = document.getElementById("add-queue");
        if (location.pathname !== pending.page) { add({ s: "cli", src: "queue", lv: "error", o: "app", text: `This command came from ${pending.page}. Open that page (its form holds the settings) and type queue there.` }); return; }
        if (!span || span.textContent !== pending.cmd) { add({ s: "cli", src: "queue", lv: "error", o: "app", text: "The form changed since this command was sent. Send it to the terminal again to queue the current settings." }); return; }
        if (!btn || btn.disabled) { add({ s: "cli", src: "queue", lv: "error", o: "app", text: "The page's validation does not allow queueing these settings now (see the messages on the page)." }); return; }
        add({ s: "cli", src: "queue", lv: "cmd", o: "app", text: pending.cmd });
        add({ s: "cli", src: "queue", lv: "ok", o: "app", text: "Queued through the page's own Add to queue (same validation, same queue). Its output appears here when it starts." });
        btn.click();
        pending = null;
        save("sf.console.pending.v1", null, sessionStorage);
        setHint("");
    }
    function sendCommand(cmd) {
        pending = { cmd, page: location.pathname };
        save("sf.console.pending.v1", pending, sessionStorage);
        setOpen(true);
        input.value = cmd;
        input.focus();
        setHint("Review the command. Press Enter (unchanged) or type queue to add it to the queue through this page's Add to queue and its validation. Nothing runs until you do.");
    }

    // ---- integration with the pages -------------------------------------------------------------------------------------------------------------
    function addSendButtons() {
        for (const box of document.querySelectorAll(".cmd#command")) {
            if (box.querySelector(".send-terminal")) continue;
            const b = h("button", { type: "button", class: "send-terminal", title: "Open the terminal with this command so you can inspect it; it is queued only when you confirm" }, "Send to Terminal");
            b.addEventListener("click", () => { const t = box.querySelector("span")?.textContent || ""; if (t) sendCommand(t); else setOpen(true); });
            box.querySelector("button")?.after(b);
        }
    }
    // pages put data-terminal='{"job": 12}' / '{"run": "runs/.../discovery/<id>", "candidate": "0_s3", "stream": "discovery"}' on their buttons
    function view(f) {
        f = f || {};
        if (f.run) watchRun(f.run, false);
        Object.assign(ui, { job: f.job !== undefined ? String(f.job) : "", run: f.run || "", cand: f.candidate || "", role: f.role || "", level: f.level || "", q: "" });
        ui.stream = f.stream || (f.job !== undefined ? "all" : f.run ? (f.role ? "llm" : "discovery") : ui.stream);
        if (f.job !== undefined) known.jobs.set(String(f.job), known.jobs.get(String(f.job)) || `job ${f.job}`);
        if (f.run) known.runs.set(f.run, f.run.split("/").pop());
        setOpen(true);
        syncInputs();
        renderAll();
    }
    document.addEventListener("click", (ev) => {
        const b = ev.target.closest?.("[data-terminal]");
        if (!b) return;
        ev.preventDefault();
        try { view(JSON.parse(b.getAttribute("data-terminal"))); } catch { view({}); }
    });
    // the Terminal button sits at the bottom of the left sidebar (header.top), below the page links, on every page
    function attachButton() {
        const side = document.querySelector("header.top");
        if (!side || side.querySelector(".side-term")) return !!side;
        termBtn = h("button", { type: "button", class: "side-term", id: "side-terminal", title: "Terminal: live activity of jobs, discovery, LLM calls and training (Ctrl+`)", "aria-controls": "sf-console", "aria-expanded": "false" },
            icon(), h("span", { class: "label" }, "Terminal"), badge = h("span", { class: "side-badge", "aria-label": "new errors" }), h("kbd", {}, "Ctrl+`"));
        termBtn.addEventListener("click", () => { if (ui.open && ui.min) { ui.min = false; apply(); } else setOpen(!ui.open); });
        const spacer = side.querySelector(".spacer");
        if (spacer) spacer.after(termBtn); else side.append(termBtn);
        return true;
    }
    function start() {
        build();
        attachButton();
        apply();
        addSendButtons();
        new MutationObserver(addSendButtons).observe(document.body, { childList: true, subtree: false });
        document.addEventListener("keydown", (e) => { if (e.ctrlKey && e.key === "`") { e.preventDefault(); setOpen(!ui.open); } });
        document.addEventListener("visibilitychange", () => { if (!document.hidden && ui.open) poll(); });
        window.addEventListener("resize", () => { if (ui.open) apply(); });
        window.addEventListener("pagehide", () => save(BUF, { entries: entries.slice(-MAX_SAVED), cursor, track }, sessionStorage));
        if (pending && location.pathname === pending.page && ui.open) { input.value = pending.cmd; }
        if (ui.open) poll();
    }
    window.SFConsole = { open: () => setOpen(true), close: () => setOpen(false), toggle: () => setOpen(!ui.open), view, send: sendCommand, command,
                         _state: () => ({ ui: { ...ui }, entries: entries.length, cursor, pending }) };
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();
