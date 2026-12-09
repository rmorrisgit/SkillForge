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

// Two-click confirmation without browser dialogs: first click arms the button for 3 s.
function armedClick(button, action) {
    button.addEventListener("click", () => {
        if (button.classList.contains("armed")) { button.classList.remove("armed"); action(); return; }
        const label = button.textContent;
        button.classList.add("armed"); button.textContent = "Click again to confirm";
        setTimeout(() => { button.classList.remove("armed"); button.textContent = label; }, 3000);
    });
}

// The Library has two collections that share navigation, filters and components: Experiments (library.html) and Skills (skills.html).
function collectionSwitch(active) {
    const host = $("collection");
    if (!host) return;
    host.replaceChildren(el("div", { class: "collection-switch", role: "tablist" },
        el("a", { href: "/library.html", class: active === "experiments" ? "on" : "", role: "tab" }, "Experiments"),
        el("a", { href: "/skills.html", class: active === "skills" ? "on" : "", role: "tab" }, "Skills")));
}

const RUN_COLORS = ["#2f6fdf", "#e07b00", "#14965a", "#d43a2f", "#7b4fd6", "#0a96ad", "#c93a8c", "#6b8f00"];

const SUITE_HELP = {
    det_fixed: "fixed start, argmax actions, 1 game",
    sto_fixed: "fixed start, sampled actions, 30 games",
    det_noop30: "random 0..30 no-op starts, argmax actions, 30 games",
};

const METRICS = {
    completion_rate: { label: "Completion rate", help: "fraction of test games that cleared level 1", format: (v) => fmt.pct(v, 0), min: 0, max: 0.2 },  // max = at least 20%; grows with the data
    first_level_fraction: { label: "First-level pellet fraction", help: "share of level 1's 244 pellets eaten (mean)", format: (v) => fmt.pct(v, 1), min: 0, max: 1 },
    score: { label: "Game score", help: "mean game points (comparable across objectives)", format: (v) => fmt.int(v), min: 0 },
    deaths: { label: "Deaths", help: "mean lives lost per game", format: (v) => fmt.num(v, 2), min: 0 },
    levels_cleared: { label: "Levels cleared", help: "mean levels cleared per game", format: (v) => fmt.num(v, 2), min: 0 },
};
