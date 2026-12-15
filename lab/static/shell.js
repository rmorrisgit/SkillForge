// SkillForge Lab shell, shared by every Lab page: tabs and the status bar. One interface: every setting is always reachable (tabs and
// collapsible sections organise them; nothing is hidden by a display mode).
// Standalone (no common.js), plain DOM, no innerHTML. Display only: nothing here changes a setting's value.

(function () {
    "use strict";
    // Visiting any Lab page means returning to / via the top-left SkillForge logo should open the replay viewer directly (skip splash).
    try { sessionStorage.setItem("skillforge.splash.seen.v1", "1"); } catch { /* private mode */ }
    const TAB_KEY = (group) => `sf.lab.tab.${location.pathname}.${group}`;
    const STATE_EVERY = 5000;     // the shell's own /api/state poll, only on pages that do not poll it themselves
    const HEALTH_EVERY = 60000;   // /api/health (the server caches the Ollama check for 30 s)

    const node = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; };
    const store = {
        get(k) { try { return localStorage.getItem(k); } catch { return null; } },
        set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode */ } },
    };

    // ---- tabs ------------------------------------------------------------------------------------------------------
    // <div class="tabbar" data-tabs="G"><button data-tab="a">…</button>…</div> … <div data-tabpane="a" data-tabgroup="G">…</div>

    function panes(group) { return [...document.querySelectorAll(`[data-tabgroup="${group}"][data-tabpane]`)]; }

    function showTab(group, tab, save = true) {
        const bar = document.querySelector(`.tabbar[data-tabs="${group}"]`);
        if (!bar) {                     // a group of accordion sections instead of tabs: showing one opens it (the others stay as they are)
            const acc = document.querySelector(`details.acc[data-tabgroup="${group}"][data-tabpane="${tab}"]`);
            if (acc) acc.open = true;
            return;
        }
        const buttons = [...bar.querySelectorAll("button[data-tab]")];
        if (!buttons.some((b) => b.dataset.tab === tab)) tab = buttons[0]?.dataset.tab;
        for (const b of buttons) { const on = b.dataset.tab === tab; b.classList.toggle("on", on); b.setAttribute("aria-selected", on ? "true" : "false"); }
        for (const p of panes(group)) p.hidden = p.dataset.tabpane !== tab;
        if (save) store.set(TAB_KEY(group), tab);
        document.dispatchEvent(new CustomEvent("sf:tab", { detail: { group, tab } }));
    }

    function setupTabs() {
        for (const bar of document.querySelectorAll(".tabbar[data-tabs]")) {
            const group = bar.dataset.tabs;
            bar.setAttribute("role", "tablist");
            for (const b of bar.querySelectorAll("button[data-tab]")) {
                b.type = "button";
                b.setAttribute("role", "tab");
                if (!b.querySelector(".tab-count")) b.append(node("span", "tab-count"));
                b.addEventListener("click", () => showTab(group, b.dataset.tab));
            }
            // ?tab=<name> opens that tab (links from other pages), else the last one used on this page
            const want = new URLSearchParams(location.search).get("tab");
            const fromUrl = want && bar.querySelector(`button[data-tab="${CSS.escape(want)}"]`) ? want : null;
            const remembered = bar.dataset.persist === "no" ? null : store.get(TAB_KEY(group));   // data-persist="no": always open on the default tab
            showTab(group, fromUrl || remembered || bar.dataset.default || "", !!fromUrl && bar.dataset.persist !== "no");
        }
    }

    // A tab's (or accordion section's) badge: how many of its settings differ from the defaults (.changed), and which one a validation
    // problem belongs to (.has-error). A section's badge is visible while it is collapsed.
    let countTimer = null;
    function countChanged() {
        clearTimeout(countTimer);
        countTimer = setTimeout(() => {
            for (const d of document.querySelectorAll("details.acc[data-tabpane]")) {
                const badge = d.querySelector(":scope > summary .tab-count");
                if (!badge) continue;
                const changed = d.querySelectorAll("input.changed, select.changed, textarea.changed, label.changed");
                const errors = d.querySelectorAll("input.has-error, select.has-error, textarea.has-error");
                badge.textContent = errors.length ? "!" : changed.length ? String(changed.length) : "";
                badge.classList.toggle("error", errors.length > 0);
                badge.title = errors.length ? `${errors.length} setting(s) in this section have a validation problem`
                    : changed.length ? `${changed.length} setting(s) differ from the defaults` : "";
                d.classList.toggle("bad", errors.length > 0);
            }
            for (const s of document.querySelectorAll("section.exp-sec[data-section]")) {      // expanded sections inside a tab: the same badge
                const badge = s.querySelector(":scope > .exp-sec-title .tab-count");
                if (!badge) continue;
                const changed = s.querySelectorAll("input.changed, select.changed, textarea.changed, label.changed");
                const errors = s.querySelectorAll("input.has-error, select.has-error, textarea.has-error");
                badge.textContent = errors.length ? "!" : changed.length ? String(changed.length) : "";
                badge.classList.toggle("error", errors.length > 0);
                badge.title = errors.length ? `${errors.length} setting(s) in this section have a validation problem`
                    : changed.length ? `${changed.length} setting(s) differ from the defaults` : "";
            }
            for (const b of document.querySelectorAll(".tabbar[data-tabs] button[data-tab]")) {
                const group = b.closest(".tabbar").dataset.tabs;
                const ps = panes(group).filter((p) => p.dataset.tabpane === b.dataset.tab);
                const badge = b.querySelector(".tab-count");
                if (!ps.length || !badge) continue;
                const changed = ps.flatMap((p) => [...p.querySelectorAll("input.changed, select.changed, textarea.changed, label.changed")]);
                const errors = ps.flatMap((p) => [...p.querySelectorAll("input.has-error, select.has-error, textarea.has-error")]);
                badge.textContent = errors.length ? "!" : changed.length ? String(changed.length) : "";
                badge.classList.toggle("error", errors.length > 0);
                badge.title = errors.length ? `${errors.length} setting(s) on this tab have a validation problem`
                    : changed.length ? `${changed.length} setting(s) differ from the defaults` : "";
            }
        }, 60);
    }

    // Validation problems point at their setting: show its tab, open its collapsed section, focus it and mark it.
    function reveal(elm) {
        if (!elm) return false;
        const pane = elm.closest("[data-tabpane]");
        if (pane) showTab(pane.dataset.tabgroup, pane.dataset.tabpane);
        for (let d = elm.closest("details"); d; d = d.parentElement?.closest("details")) d.open = true;
        elm.scrollIntoView({ behavior: "smooth", block: "center" });
        if (elm.focus) elm.focus({ preventScroll: true });
        elm.classList.add("flash");
        setTimeout(() => elm.classList.remove("flash"), 1600);
        return true;
    }

    // ---- help tooltips ---------------------------------------------------------------------------------------------
    // <span class="help-tip"><button type="button" class="help-btn" aria-label="About X" aria-describedby="T">?</button>
    //   <span class="help-pop" role="tooltip" id="T">…</span></span>
    // Shown while the pointer is over the icon or the tooltip, while the icon has keyboard focus, and after a click or tap (until a click
    // elsewhere, another tooltip opens or Escape). Escape hides a hover or focus tooltip too. Handled here for the whole page, so tooltips
    // added later (lab.js builds some) work the same. The tooltip is kept inside the window.
    function placeTip(tip) {
        const pop = tip.querySelector(":scope > .help-pop");
        if (!pop) return;
        pop.style.setProperty("--tip-dx", "0px");
        tip.classList.remove("tip-up");
        const r = pop.getBoundingClientRect(), vw = document.documentElement.clientWidth, vh = window.innerHeight, pad = 8;
        if (!r.width) return;
        const dx = r.right > vw - pad ? vw - pad - r.right : r.left < pad ? pad - r.left : 0;
        pop.style.setProperty("--tip-dx", `${Math.round(dx)}px`);
        const bar = document.body.classList.contains("has-statusbar") ? 26 : 0;
        if (r.bottom > vh - bar - pad && tip.getBoundingClientRect().top > r.height + pad) tip.classList.add("tip-up");
    }
    function closeTips(except) {
        for (const t of document.querySelectorAll(".help-tip.open")) if (t !== except) { t.classList.remove("open"); t.querySelector(".help-btn")?.setAttribute("aria-expanded", "false"); }
    }
    function setupHelpTips() {
        const show = (tip) => { tip.classList.remove("dismissed"); requestAnimationFrame(() => placeTip(tip)); };
        document.addEventListener("mouseover", (ev) => { const t = ev.target.closest?.(".help-tip"); if (t && !t.contains(ev.relatedTarget)) show(t); });
        document.addEventListener("mouseout", (ev) => { const t = ev.target.closest?.(".help-tip"); if (t && !t.contains(ev.relatedTarget)) t.classList.remove("dismissed"); });
        document.addEventListener("focusin", (ev) => { const t = ev.target.closest?.(".help-tip"); if (t) show(t); });
        document.addEventListener("focusout", (ev) => { const t = ev.target.closest?.(".help-tip"); if (t && !t.contains(ev.relatedTarget)) t.classList.remove("dismissed"); });
        document.addEventListener("click", (ev) => {
            const btn = ev.target.closest?.(".help-btn");
            if (!btn) { if (!ev.target.closest?.(".help-pop")) closeTips(null); return; }
            ev.preventDefault();                          // never activates a surrounding label or form control
            const tip = btn.closest(".help-tip"), open = !tip.classList.contains("open");
            closeTips(tip);
            tip.classList.toggle("open", open);
            btn.setAttribute("aria-expanded", String(open));
            if (open) show(tip); else tip.classList.add("dismissed");
        });
        document.addEventListener("keydown", (ev) => {
            if (ev.key !== "Escape") return;
            const shown = [...document.querySelectorAll(".help-tip")].filter((t) => t.classList.contains("open") || t.matches(":hover") || t.matches(":focus-within"));
            if (!shown.length) return;
            for (const t of shown) { t.classList.remove("open"); t.classList.add("dismissed"); t.querySelector(".help-btn")?.setAttribute("aria-expanded", "false"); }
            ev.stopPropagation();
        });
    }

    // ---- status bar ------------------------------------------------------------------------------------------------

    const bar = { el: null, items: {} };
    let lastFed = 0;          // when a page last passed its own /api/state answer
    let lastState = null, lastHealth = null, stateError = false;

    function buildBar() {
        bar.el = node("footer", "statusbar");
        bar.el.id = "statusbar";
        bar.el.setAttribute("aria-label", "Lab status");
        for (const [k, label, href] of [["server", "Server"], ["train", "Training", "/runs.html"], ["discovery", "Discovery", "/discovery.html"],
                                        ["other", "Other jobs", "/runs.html"], ["llm", "Ollama", "/discovery.html"], ["focus", "Workspace", "/overview.html"]]) {
            const item = node(href ? "a" : "span", "sb-item");
            if (href) item.href = href;
            item.append(node("span", "sb-dot"), node("span", "sb-k", label), node("span", "sb-v", "…"));
            bar.el.append(item);
            bar.items[k] = item;
        }
        document.body.append(bar.el);
        document.body.classList.add("has-statusbar");
    }

    function setItem(k, text, level, title) {
        const it = bar.items[k];
        if (!it) return;
        it.querySelector(".sb-v").textContent = text;
        it.dataset.level = level || "";
        it.title = title || "";
    }

    const count = (jobs, status) => (jobs || []).filter((j) => j.status === status).length;

    function renderBar() {
        if (!bar.el) return;
        if (stateError) setItem("server", "not reachable", "bad", "The Lab server did not answer /api/state");
        else if (lastState) setItem("server", "connected", "ok");
        const st = lastState;
        if (st) {
            const tr = count(st.train_jobs, "running"), tq = count(st.train_jobs, "queued");
            setItem("train", tr ? `${st.running || "1 running"}${tq ? ` · ${tq} queued` : ""}` : tq ? `${tq} queued${st.paused ? " (paused)" : ""}` : "idle",
                    tr ? "run" : tq && st.paused ? "warn" : "", st.paused ? "The training queue is paused" : "");
            const dr = count(st.discovery_jobs, "running"), dq = count(st.discovery_jobs, "queued");
            setItem("discovery", dr ? `${dr} running${dq ? ` · ${dq} queued` : ""}` : dq ? `${dq} queued${st.discovery_paused ? " (paused)" : ""}` : "idle",
                    dr ? "run" : dq && st.discovery_paused ? "warn" : "", st.discovery_paused ? "The discovery queue is paused" : "");
            const other = ["replay_jobs", "eval_jobs", "heatmap_jobs", "games_jobs"];
            const or = other.reduce((n, k) => n + count(st[k], "running"), 0), oq = other.reduce((n, k) => n + count(st[k], "queued"), 0);
            const heavy = st.heavy?.running;
            setItem("other", or || oq ? `${or} running · ${oq} queued` : "idle", or ? "run" : "",
                    `Replays, evaluations, heatmaps and game recordings${heavy ? `. Heavy job running: ${heavy.kind} ${heavy.name}` : ""}`);
        }
        const h = lastHealth;
        if (h) {
            const l = h.llm || {};
            const ok = l.available && (l.model ? l.model_installed : l.installed_models > 0);
            setItem("llm", !l.available ? "not reachable" : !l.model ? `${l.installed_models || 0} model${l.installed_models === 1 ? "" : "s"}` : l.model_installed ? l.model : `${l.model} not installed`,
                    !l.available ? "bad" : ok ? "ok" : "warn",
                    `${l.endpoint || ""}${l.error ? " · " + l.error : ""} (checked ${new Date((h.llm_checked || 0) * 1000).toLocaleTimeString()}; Discovery needs it, training does not)`);
            const f = h.workspace_view || {};
            setItem("focus", f.focus ? `focused on ${f.focus}` : "whole workspace", f.focus ? "warn" : "", f.focus_path || "No library focus: every library is shown");
        }
    }

    async function getJSON(path) {
        const r = await fetch(path);
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
    }

    async function pollState() {
        if (document.hidden || Date.now() - lastFed < STATE_EVERY + 1500) return;
        try { lastState = await getJSON("/api/state"); stateError = false; } catch { stateError = true; }
        renderBar();
    }

    async function pollHealth() {
        if (document.hidden && lastHealth) return;
        try { lastHealth = await getJSON("/api/health"); } catch { /* server state is reported by the state poll */ }
        renderBar();
    }

    // the Lab terminal (console.js, console.css) on every page: its Terminal button sits at the left of this bar
    function loadConsole() {
        if (document.getElementById("sf-console-js")) return;
        const css = document.createElement("link");
        css.rel = "stylesheet"; css.href = "/console.css";
        document.head.append(css);
        const js = document.createElement("script");
        js.src = "/console.js"; js.id = "sf-console-js";
        document.body.append(js);
    }

    // ---- responsive navigation drawer (<= 900px) -------------------------------------------------------------------
    // On desktop (> 900px) header.top is the fixed left sidebar. At <= 900px it becomes a compact top bar with a
    // hamburger button on the left, SkillForge Lab branding, and the Terminal button on the right; the existing <nav>
    // slides out from the left as a drawer with section headings, active-page highlighting, close button and backdrop.
    function setupNavDrawer() {
        const header = document.querySelector("header.top");
        const nav = header?.querySelector("nav");
        if (!header || !nav || header.querySelector(".nav-toggle")) return;
        nav.id = nav.id || "sf-nav-drawer";

        const toggle = node("button", "nav-toggle");
        toggle.type = "button";
        toggle.setAttribute("aria-label", "Open navigation menu");
        toggle.setAttribute("aria-expanded", "false");
        toggle.setAttribute("aria-controls", nav.id);
        toggle.title = "Navigation menu";
        const bars = node("span", "nav-toggle-bars");
        bars.setAttribute("aria-hidden", "true");
        bars.append(node("span"), node("span"), node("span"));
        toggle.append(bars);
        header.prepend(toggle);

        const head = node("div", "nav-drawer-head");
        const brandClone = node("span", "nav-drawer-brand");
        brandClone.append(document.createTextNode("SkillForge "), node("span", "", "Lab"));
        const closeBtn = node("button", "nav-close", "✕");
        closeBtn.type = "button";
        closeBtn.setAttribute("aria-label", "Close navigation menu");
        closeBtn.title = "Close menu (Esc)";
        head.append(brandClone, closeBtn);
        nav.prepend(head);

        const backdrop = node("div", "nav-backdrop");
        backdrop.setAttribute("aria-hidden", "true");
        document.body.append(backdrop);

        const mq = window.matchMedia("(max-width: 900px)");
        const setDrawer = (open, restoreFocus = false) => {
            const next = Boolean(open && mq.matches);
            document.body.classList.toggle("nav-open", next);
            toggle.setAttribute("aria-expanded", String(next));
            if (!next && restoreFocus) toggle.focus();
        };

        toggle.addEventListener("click", () => setDrawer(!document.body.classList.contains("nav-open")));
        closeBtn.addEventListener("click", () => setDrawer(false, true));
        backdrop.addEventListener("click", () => setDrawer(false, true));
        nav.addEventListener("click", (ev) => { if (ev.target.closest("a")) setDrawer(false); });
        document.addEventListener("keydown", (ev) => {
            if (ev.key === "Escape" && document.body.classList.contains("nav-open")) {
                ev.preventDefault();
                setDrawer(false, true);
            }
        });
        mq.addEventListener("change", (ev) => { if (!ev.matches) setDrawer(false); });
    }

    function attachThemeToggle() {
        const side = document.querySelector("header.top");
        if (!side || side.querySelector(".side-theme") || !window.SFTheme?.createToggleButton) return;
        const btn = window.SFTheme.createToggleButton({
            id: "side-theme-toggle",
            className: "side-theme",
            size: 15,
            showLabel: true,
        });
        const spacer = side.querySelector(".spacer");
        if (spacer) spacer.after(btn);
        else side.append(btn);
    }

    // ---- start -----------------------------------------------------------------------------------------------------

    function start() {
        setupNavDrawer();
        attachThemeToggle();
        setupTabs();
        setupHelpTips();
        if (document.querySelector(".tabbar[data-tabs], details.acc[data-tabpane], section.exp-sec[data-section]")) {
            // markChanged() and the validation marks toggle .changed / .has-error; follow them (pages without tabs skip this)
            new MutationObserver((list) => { if (list.some((m) => m.target.matches?.("input, select, textarea, label, .field"))) countChanged(); })
                .observe(document.querySelector("main") || document.body, { subtree: true, attributes: true, attributeFilter: ["class"] });
            document.addEventListener("input", countChanged);
        }
        buildBar();
        renderBar();
        loadConsole();
        setTimeout(pollState, 1200);       // pages that poll /api/state themselves feed the bar first
        setInterval(pollState, STATE_EVERY);
        pollHealth();
        setInterval(pollHealth, HEALTH_EVERY);
    }

    window.SFShell = {
        // pages that already poll /api/state pass the answer here, so the bar costs no extra request
        state(st) { lastState = st; stateError = false; lastFed = Date.now(); renderBar(); },
        stateError() { stateError = true; lastFed = Date.now(); renderBar(); },
        showTab, reveal, refreshCounts: countChanged,
    };

    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();
