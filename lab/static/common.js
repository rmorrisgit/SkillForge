// SkillForge Lab: helpers shared by the Lab and Compare pages.

const $ = (id) => document.getElementById(id);

async function api(path, body) {
    const opts = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
    const res = await fetch("/api/" + path, opts);
    let data;
    try { data = await res.json(); } catch { data = { error: `HTTP ${res.status}` }; }
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
}

// el("div", {class: "x", onclick: fn}, child, "text", ...)
function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
        if (v === null || v === undefined || v === false) continue;
        if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
        else if (k === "class") node.className = v;
        else if (k === "html") node.innerHTML = v;
        else node.setAttribute(k, v === true ? "" : v);
    }
    for (const c of children.flat()) {
        if (c === null || c === undefined || c === false) continue;
        node.append(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return node;
}

// The shared help icon and its tooltip (shell.js shows it on hover, keyboard focus, click or tap; Escape hides it). `about` names the
// setting for screen readers ("About <about>"); the content can hold elements (code, b). The same markup is written by hand in pages.
let helpTipSeq = 0;
function helpTip(about, ...content) {
    const id = `help-tip-${++helpTipSeq}`;
    return el("span", { class: "help-tip" },
        el("button", { type: "button", class: "help-btn", "aria-label": `About ${about}`, "aria-describedby": id, "aria-expanded": "false" }, "?"),
        el("span", { class: "help-pop", role: "tooltip", id }, ...content));
}

const fmt = {
    int: (v) => (v === null || v === undefined || v === "") ? "—" : Math.round(v).toLocaleString("en-US"),
    num: (v, d = 1) => (v === null || v === undefined || v === "") ? "—" : Number(v).toFixed(d),
    pct: (v, d = 1) => (v === null || v === undefined || v === "") ? "—" : (100 * v).toFixed(d) + "%",
    steps: (v) => {
        if (v === null || v === undefined || v === "") return "—";
        if (v >= 1e6) return (v / 1e6).toFixed(v % 1e6 === 0 ? 0 : 2).replace(/\.?0+$/, "") + "M";
        if (v >= 1e3) return (v / 1e3).toFixed(0) + "k";
        return String(v);
    },
    dur: (s) => {
        if (s === null || s === undefined || !isFinite(s)) return "—";
        s = Math.max(0, Math.round(s));
        const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
        return h ? `${h}h ${String(m).padStart(2, "0")}m` : m ? `${m}m ${String(sec).padStart(2, "0")}s` : `${sec}s`;
    },
    time: (t) => t ? new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "—",
    value: (v) => {
        if (v === null || v === undefined) return "—";
        if (typeof v === "object") return JSON.stringify(v);
        return String(v);
    },
};

function toast(text) {
    let t = document.querySelector(".toast");
    if (!t) { t = el("div", { class: "toast" }); document.body.append(t); }
    t.textContent = text;
    t.classList.add("show");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => t.classList.remove("show"), 2200);
}

async function copyText(text) {
    try { await navigator.clipboard.writeText(text); toast("Copied"); }
    catch {
        const ta = el("textarea", {}, text); document.body.append(ta); ta.select();
        document.execCommand("copy"); ta.remove(); toast("Copied");
    }
}

// Model classification (lab/model_class.py): one set of labels and badges for the Library, Overview, Runs and Compare.
const EXEC_LABEL = { none: "None", single_step: "Single-step", multi_step: "Multi-step" };
const POLICY_LABEL = { standard: "Standard", skill_aware: "Skill-aware", hybrid: "Hybrid" };
// The four PPO policy variants (lab/model_class.py VARIANTS is the source; /api/info "variants" carries it too). Always listed by every filter and
// selector, whether or not a model of that variant exists. Labels name the algorithm family PPO; a model of another algorithm shows its own label.
const MODEL_VARIANTS = [
    { id: "standard", label: "Standard PPO", short: "Standard", policy: "standard", execution: "none",
      help: "Primitive actions and ordinary observations. No capabilities." },
    { id: "skill_aware", label: "Skill-aware PPO", short: "Skill-aware", policy: "skill_aware", execution: "none",
      help: "Primitive actions plus capability observations. Capabilities are observed only, never selected or executed (information-only control)." },
    { id: "hybrid_single_step", label: "Single-step Hybrid PPO", short: "Single-step Hybrid", policy: "hybrid", execution: "single_step",
      help: "Primitive actions and selectable single-step capabilities." },
    { id: "hybrid_multi_step", label: "Multi-step Hybrid PPO", short: "Multi-step Hybrid", policy: "hybrid", execution: "multi_step",
      help: "Primitive actions and selectable multi-step capabilities (options of up to K steps)." },
];
function modelClassLabel(c) { return c && c.label ? c.label : "Unclassified"; }
// One sentence a reader can use to tell observing capabilities from executing them.
function modelClassObserveExecute(c) {
    if (!c) return "";
    const obs = c.observations && c.observations.capabilities
        ? `observes capabilities (${{ availability: "availability only", skill: "availability and primitive action", outcomes: "availability, action and predicted outcomes" }[c.observations.level] || c.observations.level})`
        : "no capability observations";
    const exe = c.execution === "none" ? "executes no capabilities" : c.execution === "single_step" ? "selects and executes capabilities, one step each"
        : `selects and executes capabilities as options of up to ${c.max_option_steps} steps`;
    return `${obs}; ${exe}`;
}
function modelClassBadge(c) {
    const tip = !c ? "no configuration or metadata to classify from"
        : `${modelClassLabel(c)}: ${modelClassObserveExecute(c)}` + (c.algorithm && c.algorithm.name ? ` · ${c.algorithm.name}` : "") + " (from config and metadata)";
    return el("span", { class: `badge ${c ? "v-" + c.variant : ""}`, "data-class": c ? `${c.policy}/${c.execution}` : "none", "data-variant": c ? c.variant : "none", title: tip }, modelClassLabel(c));
}
// Stable identity of the capability set a model used (hash when recorded, else the manifest path); "" when none.
function modelCapsetKey(c) { const s = c && c.capability_set; return s ? (s.manifest_hash || s.manifest || "") : ""; }

// "View in Terminal": opens the Lab terminal (console.js) filtered to a job, a discovery run, a candidate or an agent role. Nothing is run.
function terminalButton(filter, label = "View in Terminal") {
    return el("button", { class: "small", type: "button", "data-terminal": JSON.stringify(filter), title: "Open the terminal with this activity selected (nothing is run)" }, label);
}

// Two-click confirmation without browser dialogs: first click arms the button for 3 s.
function armedClick(button, action) {
    button.addEventListener("click", () => {
        if (button.classList.contains("armed")) { button.classList.remove("armed"); action(); return; }
        const label = button.textContent;
        button.classList.add("armed"); button.textContent = "Click again to confirm";
        setTimeout(() => { button.classList.remove("armed"); button.textContent = label; }, 3000);
    });
}

const RUN_COLORS = ["#2f6fdf", "#e07b00", "#14965a", "#d43a2f", "#7b4fd6", "#0a96ad", "#c93a8c", "#6b8f00"];

const SUITE_HELP = {
    det_fixed: "fixed start, argmax actions, 1 game",
    sto_fixed: "fixed start, sampled actions, 30 games",
    det_noop30: "random 0..30 no-op starts, argmax actions, 30 games",
};

// Readable names for the evaluation protocols (the ids above stay the values and the data column prefixes). The game count is the
// run's own when it is known, else the protocol's usual one.
const SUITE_LABELS = {
    det_fixed: { mode: "Deterministic", start: "Fixed start", games: 1 },
    sto_fixed: { mode: "Stochastic", start: "Fixed start", games: 30 },
    det_noop30: { mode: "Deterministic", start: "Random start delay", games: 30 },
};
function suiteLabel(id, episodes) {
    const s = SUITE_LABELS[id];
    const n = Number.isInteger(episodes) && episodes > 0 ? episodes : s?.games;
    const games = n ? ` (${n} game${n === 1 ? "" : "s"})` : "";
    return s ? `${s.mode} \u2014 ${s.start}${games}` : `${id}${games}`;
}

const METRICS = {
    completion_rate: { label: "Completion rate", help: "fraction of test games that cleared level 1", format: (v) => fmt.pct(v, 0), min: 0, max: 0.2 },  // max = at least 20%; grows with the data
    first_level_fraction: { label: "First-level pellet fraction", help: "share of level 1's 244 pellets eaten (mean)", format: (v) => fmt.pct(v, 1), min: 0, max: 1 },
    score: { label: "Game score", help: "mean game points (comparable across objectives)", format: (v) => fmt.int(v), min: 0 },
    deaths: { label: "Deaths", help: "mean lives lost per game", format: (v) => fmt.num(v, 2), min: 0 },
    levels_cleared: { label: "Levels cleared", help: "mean levels cleared per game", format: (v) => fmt.num(v, 2), min: 0 },
};
