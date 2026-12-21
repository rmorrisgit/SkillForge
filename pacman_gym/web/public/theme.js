// Shared light/dark theme manager for SkillForge (public frontend and SkillForge Lab).
// Loaded synchronously in <head> so the saved theme is applied before first paint (light mode is the default; a visitor's own choice is saved and kept).
(function (root) {
    "use strict";
    const STORAGE_KEY = "skillforge.theme.v1";
    const NS = "http://www.w3.org/2000/svg";

    // Official Lucide 24x24 outline icons (sun and moon, stroke-width 2)
    const ICONS = {
        sun: [
            ["circle", { cx: "12", cy: "12", r: "4" }],
            ["path", { d: "M12 2v2" }],
            ["path", { d: "M12 20v2" }],
            ["path", { d: "m4.93 4.93 1.41 1.41" }],
            ["path", { d: "m17.66 17.66 1.41 1.41" }],
            ["path", { d: "M2 12h2" }],
            ["path", { d: "M20 12h2" }],
            ["path", { d: "m6.34 17.66-1.41 1.41" }],
            ["path", { d: "m19.07 4.93-1.41 1.41" }],
        ],
        moon: [
            ["path", { d: "M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z" }],
        ],
    };

    function normalize(v) {
        return v === "dark" ? "dark" : "light";
    }

    function readStored() {
        try {
            return normalize(localStorage.getItem(STORAGE_KEY));
        } catch {
            return "light";
        }
    }

    function writeStored(theme) {
        try {
            localStorage.setItem(STORAGE_KEY, theme);
        } catch { /* private mode */ }
    }

    function makeIcon(name, size) {
        const svg = document.createElementNS(NS, "svg");
        svg.setAttribute("viewBox", "0 0 24 24");
        svg.setAttribute("width", String(size));
        svg.setAttribute("height", String(size));
        svg.setAttribute("fill", "none");
        svg.setAttribute("stroke", "currentColor");
        svg.setAttribute("stroke-width", "2");
        svg.setAttribute("stroke-linecap", "round");
        svg.setAttribute("stroke-linejoin", "round");
        svg.setAttribute("aria-hidden", "true");
        for (const [tag, attrs] of ICONS[name] || ICONS.sun) {
            const el = document.createElementNS(NS, tag);
            for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
            svg.appendChild(el);
        }
        return svg;
    }

    function syncButton(btn, theme) {
        if (!btn) return;
        if (!btn._sfThemeBound) {
            btn._sfThemeBound = true;
            btn.addEventListener("click", () => toggle());
        }
        const isLight = theme === "light";
        const label = isLight ? "Switch to dark mode" : "Switch to light mode";
        const size = Number(btn.dataset.iconSize) || 16;
        const iconSlot = btn.querySelector(".sf-theme-ico") || btn;
        iconSlot.replaceChildren(makeIcon(isLight ? "moon" : "sun", size));
        const textSlot = btn.querySelector(".sf-theme-label");
        if (textSlot) textSlot.textContent = isLight ? "Dark mode" : "Light mode";
        btn.setAttribute("aria-label", label);
        btn.setAttribute("aria-pressed", String(isLight));
        btn.title = label;
    }

    function syncAllButtons(theme) {
        if (typeof document === "undefined") return;
        for (const btn of document.querySelectorAll("[data-theme-toggle]")) {
            syncButton(btn, theme);
        }
    }

    function apply(theme, { persist = false, notify = false } = {}) {
        const next = normalize(theme);
        if (typeof document !== "undefined" && document.documentElement) {
            document.documentElement.dataset.theme = next;
        }
        if (persist) writeStored(next);
        syncAllButtons(next);
        if (notify && typeof document !== "undefined") {
            document.dispatchEvent(new CustomEvent("sf:theme", { detail: { theme: next } }));
        }
        return next;
    }

    function get() {
        if (typeof document !== "undefined" && document.documentElement?.dataset.theme) {
            return normalize(document.documentElement.dataset.theme);
        }
        return readStored();
    }

    function set(theme) {
        return apply(theme, { persist: true, notify: true });
    }

    function toggle() {
        return set(get() === "light" ? "dark" : "light");
    }

    function createToggleButton({ id = "sf-theme-toggle", className = "sf-theme-btn", size = 16, showLabel = false } = {}) {
        const btn = document.createElement("button");
        btn.type = "button";
        if (id) btn.id = id;
        btn.className = className;
        btn.dataset.themeToggle = "1";
        btn.dataset.iconSize = String(size);
        const ico = document.createElement("span");
        ico.className = "sf-theme-ico";
        ico.setAttribute("aria-hidden", "true");
        btn.appendChild(ico);
        if (showLabel) {
            const lbl = document.createElement("span");
            lbl.className = "sf-theme-label";
            btn.appendChild(lbl);
        }
        syncButton(btn, get());
        return btn;
    }

    // Apply immediately before first paint (light mode unless the visitor saved dark)
    apply(readStored(), { persist: false, notify: false });

    // Sync any static buttons once DOM is parsed, and keep tabs in sync via storage events
    if (typeof document !== "undefined") {
        const wireStatic = () => {
            for (const btn of document.querySelectorAll("[data-theme-toggle]")) {
                if (!btn._sfThemeBound) {
                    btn._sfThemeBound = true;
                    btn.addEventListener("click", () => toggle());
                }
                syncButton(btn, get());
            }
        };
        if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", wireStatic);
        else wireStatic();
    }

    if (typeof window !== "undefined") {
        window.addEventListener("storage", (ev) => {
            if (ev.key === STORAGE_KEY) apply(ev.newValue, { persist: false, notify: true });
        });
    }

    root.SFTheme = { STORAGE_KEY, get, set, toggle, createToggleButton, syncButton };
})(typeof globalThis !== "undefined" ? globalThis : window);
